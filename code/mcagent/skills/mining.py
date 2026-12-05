"""A bounded descent through one observed, supported staircase column."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from contextlib import closing
from itertools import chain
from time import monotonic
from typing import TYPE_CHECKING, Any

from mcagent.cardhit import card_hit

from ..client import FATAL, ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import CraftSlotUnavailable, failure, rec
from .block_table import BLOCK_TABLE
from .camp_plan import empty_slot_count, is_protected_cell
from .declutter import drop_junk_in_place
from .items import (
    AIR, NAV_FAIL_CODES, PASSABLE_COVER, PICKAXE_ORDER, SOLID_SUPPORT, STONE_OR_BETTER_PICKS, bare, best_pickaxe,
    is_clear_space, is_safe_solid_floor, stack_remaining_durability,
)
from .mining_terrain import (
    MINING_PROBE_MAX_AGE_S, has_mining_view, mining_block, mining_blocks, mining_name, mining_names, section_mining_blocks,
)
from .observations import observe_block
from .pick_budget import IRON_PICK_INGOTS, iron_pick_entries, permits_iron_pick_replacement
from .recipes import (
    RECIPES, _craft_needs_empty_slot, _ingredient_items, clear_craft_slot_before_request, craft_bag_counts, craft_once,
    craft_recipe, craft_table_cooling, craft_window_backoff_reason, has_craft_materials,
)
from .sightline import DIG_EYE_REACH, EYE_HEIGHT_STANDING, TEMP_STATION_REACH, block_cell, can_reach_block, eye_to_block_dist
from .terrain_scan import OCCLUDED
from .voxel_cache import Cell, client_get_blocks_batch, has_batch_get_blocks, track_local_mutation, voxel_cache_for
from .world_memo import memo_for

if TYPE_CHECKING:
    from .safety_escape import BlockReader

WATER_BLOCKS = frozenset({"water", "flowing_water", "bubble_column"})
MINE_FLUIDS = WATER_BLOCKS | {"lava", "flowing_lava"}
CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
PEEL_SURFACE = frozenset(("grass_block", "dirt", "coarse_dirt", "podzol", "leaf_litter"))
_CLEAR_AIR = AIR - {"void_air"}
_CLEAR_WITH_COVER = _CLEAR_AIR | PASSABLE_COVER
SURFACE_MINE_COVER = PASSABLE_COVER | {"snow", "snow_block"}
STAIR_GRAVITY_BLOCKS = frozenset({"gravel", "sand", "red_sand"})
_GROUND_COVER = PASSABLE_COVER - {"vine", "glow_lichen"}
_GROUND_CUT_NAMES = _GROUND_COVER | {"snow"}
_CLEAR_WITH_GROUND_COVER = _CLEAR_AIR | _GROUND_COVER
_ColumnSnapshot = tuple[tuple[str, ...], bool, dict[Cell, dict]]  # Names, fluid-free, and observed blocks.
BeforeMiningDig = Callable[[Cell], Generator[dict, None, bool | None]]
_COVERED_FLOOR = SOLID_SUPPORT | {"bedrock"}
_COVERED_CLEARABLE = SOLID_SUPPORT | {"snow_block"}
_UNREAD_FOOTING = frozenset(("", OCCLUDED, "unknown"))
_STONE_PICK_ONLY = frozenset({"stone_pickaxe"})
CONSERVATION_PICKS = ("stone_pickaxe", "copper_pickaxe")
# Only name a cheaper tool when the observed block is safe to harvest at stone tier.
CONSERVATION_BLOCKS = frozenset({
    "stone", "deepslate", "cobblestone", "cobbled_deepslate", "tuff", "granite", "diorite", "andesite",
    "calcite", "dripstone_block", "sandstone", "red_sandstone", "terracotta", "clay",
    "smooth_basalt", "amethyst_block", "mossy_cobblestone", "stone_bricks",
    "dirt", "coarse_dirt", "grass_block", "rooted_dirt", "podzol", "sand", "red_sand", "gravel",
    "coal_ore", "deepslate_coal_ore", "iron_ore", "deepslate_iron_ore", "copper_ore", "deepslate_copper_ore",
    "lapis_ore", "deepslate_lapis_ore", "raw_iron_block", "raw_copper_block",
})
_STONE_SPARE_REPLACEABLE = frozenset({"stone_pickaxe", "copper_pickaxe", "iron_pickaxe"})
_STONE_SPARE_USES = 8
_STONE_RECIPE_MATERIALS = _ingredient_items(RECIPES["stone_pickaxe"].ingredients[0][0])
_FURNACE_MATERIALS = _ingredient_items(RECIPES["furnace"].ingredients[0][0])
_TABLE = "crafting_table"
_CUT_REPLAN_CODES = frozenset({"dig_unconfirmed", "out_of_reach", "protected_region"})
_WORKSITE_FAILURES = frozenset({
    "missing_item", "missing_ingredients", "need_crafting_table", "no_window",
    "inventory_full", "protected_region", "out_of_reach", "blocked_by_self", "place_failed", "no_support",
})


class MineStepUnsafe(Replan):
    """The inspected column changed. The caller may observe an alternate route."""

    def __init__(
        self, stage: str, message: str, *, raised_stance: Cell | None = None,
        reason: str | None = None, origin: Cell | None = None, plugged_cell: Cell | None = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.raised_stance = raised_stance
        self.reason = reason
        self.origin = origin
        self.plugged_cell = plugged_cell


class MineStepRouteCooling(Replan):
    """Segmented navigation cooled the landing; the miner is still safe at the origin."""


class MiningToolUnavailable(Replan):
    """The required pick is missing or the dig returned a tool warning (API §4.2)."""


def under_feet(cur: Sequence[float], pos: Sequence[int]) -> bool:
    return (math.floor(cur[0]) == pos[0] and math.floor(cur[2]) == pos[2]
            and pos[1] < cur[1])


def matches_fluid(block: Mapping[str, Any] | None, names: frozenset[str] = MINE_FLUIDS) -> bool:
    if not block:
        return False
    props = block.get("properties")
    return bare(block.get("name")) in names or (
        isinstance(props, Mapping) and props.get("waterlogged") in (True, "true")
    )


def _dry_name(block: dict) -> str:
    name = bare(block.get("name"))
    return f"waterlogged:{name}" if (block.get("properties") or {}).get("waterlogged") in (True, "true") else name


def _mine_column_cells(pos: Sequence[int]) -> list[Cell]:
    x, y, z = pos
    cells = [(x, y + dy, z) for dy in (-1, 3, 2, 1, 0)]
    cells.extend((x + dx, y + dy, z + dz) for dy in (0, 1, 2) for dx, dz in CARDINALS)
    return cells


def _column_from_blocks(cells: Sequence[Cell], blocks: dict[Cell, dict]) -> _ColumnSnapshot:
    names = tuple(_dry_name(blocks[cell]) for cell in cells[:5])
    dry = all(block.get("name") and not matches_fluid(block) for block in blocks.values())
    return names, dry, blocks

def _mine_column(ex: Executor, pos: Sequence[int], *, force: bool = False,
                 blocks: Mapping[Cell, dict] | None = None, max_age_s: float | None = None) -> _ColumnSnapshot:
    cells = _mine_column_cells(pos)
    if not has_batch_get_blocks(ex.client):
        return _column_from_blocks(cells, client_get_blocks_batch(
            ex.client, cells, use_cache=not (force or max_age_s is not None),
        ))
    return _column_from_blocks(cells, mining_blocks(ex, cells, force=force, snapshot=blocks, max_age_s=max_age_s))


def _thin_snow(block: dict) -> bool:
    # is_clear_space defaults missing layers to one; mining needs positive evidence.
    return "layers" in (block.get("properties") or {}) and is_clear_space(block)


def cuttable_ground_cover(name: str, block: dict) -> bool:
    """Recognize diggable low cover from a dry name; it cannot provide support."""
    return (name in _GROUND_COVER or (name == "snow" and _thin_snow(block))) and block.get("diggable") is not False


def cuttable_stair_gravity(name: str, block: dict) -> bool:
    """Recognize loose blocks that may be removed, never used as stair support."""
    return name in STAIR_GRAVITY_BLOCKS and block.get("diggable") is not False


def _safe_column(
    column: _ColumnSnapshot, solid: frozenset[str], pos: Sequence[int], *,
    cleared: bool = False, surface: bool = False, ground_cover: bool = False, gravity_cuts: bool = False,
) -> bool:
    (support, roof, head, body, feet), dry, blocks = column
    if gravity_cuts and (roof not in solid or any(_dry_name(block) == "void_air" for block in blocks.values())):
        return False
    if surface and dry:
        x, y, z = pos

        def surface_cover(name: str, dy: int) -> bool:
            return name in PASSABLE_COVER or (name == "snow" and _thin_snow(blocks[x, y + dy, z]))

        return ((support in solid or support == "snow_block")
                and (roof in solid or roof in _CLEAR_AIR or roof == "snow_block" or surface_cover(roof, 3))
                and all(name in _CLEAR_AIR or (not cleared and (
                    name in solid or name == "snow_block" or surface_cover(name, dy)
                )) for name, dy in ((head, 2), (body, 1), (feet, 0))))
    if not dry or support not in solid:
        return False
    if roof not in solid and roof not in _CLEAR_AIR:
        x, y, z = pos
        if not (ground_cover and cuttable_ground_cover(roof, blocks[x, y + 3, z])):
            return False
    if (ground_cover or gravity_cuts) and not cleared:
        x, y, z = pos
        return all(
            name in _CLEAR_AIR or name in solid
            or (ground_cover and cuttable_ground_cover(name, blocks[x, y + dy, z]))
            or (gravity_cuts and cuttable_stair_gravity(name, blocks[x, y + dy, z]))
            for dy, name in ((2, head), (1, body), (0, feet))
        )
    return all(name in _CLEAR_AIR or (not cleared and name in solid) for name in (head, body, feet))


def safe_mine_column(ex: Executor, pos: Sequence[int], *,
                     solid: frozenset[str] = SOLID_SUPPORT, force: bool = False,
                     blocks: Mapping[Cell, dict] | None = None, max_age_s: float | None = None,
                     surface: bool = False, ground_cover: bool = False, gravity_cuts: bool = False) -> bool:
    """Check the support, roof, three cuts and their four horizontal faces."""
    column = _mine_column(ex, pos, force=force, blocks=blocks, max_age_s=max_age_s)
    return _safe_column(column, solid, pos, surface=surface, ground_cover=ground_cover, gravity_cuts=gravity_cuts)


def _best_allowed_pick(state: State, allowed: frozenset[str]) -> str | None:
    return next((item for item in PICKAXE_ORDER if item in allowed and state.count(item) > 0), None)


def _conservation_pick_left(state: State, reserve: int) -> bool:
    """A named cheap pick that still outlasts the shelter exit reserve."""
    inv = state.inventory or {}
    for row in chain(inv.get("items") or (), (inv.get("offhand"),)):
        if isinstance(row, Mapping) and bare(row.get("name")) in CONSERVATION_PICKS:
            left = stack_remaining_durability(row)
            if left is not None and left > reserve:
                return True
    return False


def _low_pick_budget(state: State, allowed: frozenset[str]) -> bool:
    inv = state.inventory or {}
    # The hand mirrors a hotbar slot in items; offhand may be listed separately.
    slots = set()
    total = 0
    for row in chain(inv.get("items") or (), (inv.get("offhand"),)):
        if not isinstance(row, Mapping) or bare(row.get("name")) not in allowed:
            continue
        slot = row.get("slot")
        if slot is not None:
            if slot in slots:
                continue
            slots.add(slot)
        left = stack_remaining_durability(row)
        if left is None:
            return False
        total += max(0, left) * row.get("count", 1)
        if total > _STONE_SPARE_USES:
            return False
    return total > 0


def low_conservation_pick_budget(
    state: State, allowed: Collection[str], *, threshold: int = _STONE_SPARE_USES,
) -> bool:
    """Include a broken/missing cheap pick, but never count iron-tier wear toward its budget."""
    if not any(pick in allowed for pick in CONSERVATION_PICKS) or not any(
        left is not None and left > 0 for _, _, left in iron_pick_entries(state, include_offhand=False)
    ):
        return False
    inv = state.inventory
    offhand = (inv.get("offhand") or {}).get("slot")
    total = 0
    for row in inv.get("items") or ():
        if (not isinstance(row, Mapping) or not row.get("count")
                or (offhand is not None and row.get("slot") == offhand)):
            continue
        name = bare(row.get("name"))
        if name not in CONSERVATION_PICKS or name not in allowed:
            continue
        left = stack_remaining_durability(row)
        if left is None:
            return False
        total += max(0, left)
        if total > threshold:
            return False
    return True


def select_conservation_pick(
    state: State, target_name: str, allowed_picks: Collection[str], *,
    minimum: int = 2, guarded: bool = False, fast_pick_reserve: int | None = None,
) -> str | None:
    """Choose a named pick for common terrain without spending diamond-tier wear first."""
    if bare(target_name) not in CONSERVATION_BLOCKS:
        return None
    reserve = 0
    if guarded:
        from .iron_trip import MIN_EXIT_USES

        reserve = MIN_EXIT_USES
    inv = state.inventory
    offhand_slot = (inv.get("offhand") or {}).get("slot")
    # Only sealed-shelter work is bounded by its recorded exit reserve; open trips keep
    # the two-spare descent rule in iron_trip.
    shelter_mining = bool(state.get_sealed_shelter())
    best = {}
    high_pick = False
    reserve_covered = False
    spares = 0
    iron_total = 0
    for row in inv.get("items") or ():
        if (not isinstance(row, Mapping) or not row.get("count")
                or (offhand_slot is not None and row.get("slot") == offhand_slot)):
            continue
        pick = bare(row.get("name"))
        if pick not in STONE_OR_BETTER_PICKS or (left := stack_remaining_durability(row) or 0) <= 0:
            continue
        if reserve and left >= reserve:
            spares += 1  # Picks are unstackable; held is a mirror, not a separate tool.
        best[pick] = max(left, best.get(pick, 0))
        if pick == "iron_pickaxe":
            iron_total += left
        if pick not in CONSERVATION_PICKS:
            high_pick = True
            if reserve and left > reserve and shelter_mining:
                reserve_covered = True
    if not high_pick:
        return None
    if spares > 2:
        reserve = 0

    held = inv.get("held") or {}
    held_name = bare(held.get("name"))
    held_left = stack_remaining_durability(held) or 0
    for pick in CONSERVATION_PICKS:
        if pick not in allowed_picks:
            continue
        # §4.2 retains the matching hand, even if another slot of that name lasts longer.
        left = held_left if pick == held_name and held_left > 0 else best.get(pick, 0)
        if left < minimum:
            continue
        short = reserve and reserve <= left < reserve + minimum
        if short:
            if not reserve_covered:
                continue
            # The untouched high-tier pick already pays for unsealing; wearing this one below
            # MIN_EXIT_USES no longer strands the trip.
            card_hit("C-1498", f"高阶镐覆盖出口 {reserve} 耐久，普通开凿改用 {pick}")
        if pick == "stone_pickaxe" and "copper_pickaxe" in allowed_picks and best.get("copper_pickaxe", 0) >= minimum:
            card_hit("C-1084", "普通开凿优先使用石镐")
        if (fast_pick_reserve is not None and "diamond_pickaxe" in allowed_picks
                and best.get("diamond_pickaxe", 0) >= max(300, fast_pick_reserve + 200)):
            card_hit("C-1627", f"普通开凿跳过高耐久钻镐，改用 {pick}")
        return pick
    # 12-05 赛后：C-1627 用铁镐顶替原 C-1044 快镐里的钻镐，但门槛照旧——
    # 快镐路径（fast_pick_reserve）只在铁镐合计耐久富余、或原先会动用的钻镐/下界合金镐耐久富余时才点名铁镐，
    # 否则交回调用方走石镐预算或补石镐，免得把挖钻要用的铁镐磨在普通岩层上；
    # 普通路径上包里还有能用的石/铜镐时同样不改用铁镐。
    if fast_pick_reserve is not None:
        use_iron = (iron_total >= max(350, fast_pick_reserve + 250)
                    or max(best.get("diamond_pickaxe", 0), best.get("netherite_pickaxe", 0))
                    >= max(300, fast_pick_reserve + 200))
    else:
        use_iron = max((best.get(pick, 0) for pick in CONSERVATION_PICKS), default=0) < minimum
    if "iron_pickaxe" in allowed_picks and (not reserve or shelter_mining) and use_iron:
        iron_left = held_left if held_name == "iron_pickaxe" else best.get("iron_pickaxe", 0)
        backup_left = max(best.get("diamond_pickaxe", 0), best.get("netherite_pickaxe", 0))
        if iron_left >= minimum and max(iron_left - minimum, backup_left) >= max(reserve, fast_pick_reserve or 0):
            card_hit("C-1627", "普通开凿显式选铁镐，保留钻镐或下界合金镐")
            return "iron_pickaxe"
    return None


def _prepare_cut_pick(
    ex: Executor, state: State, name: str, allowed: frozenset[str], *, guarded: bool,
) -> Generator[dict, None, tuple[str | None, str]]:
    inv = state.refresh_inventory(ex.client)
    tool = select_conservation_pick(state, name, allowed, minimum=1, guarded=guarded)
    held = inv.get("held") or {}
    if tool is not None and (not guarded or (
        bare(held.get("name")) in allowed and (stack_remaining_durability(held) or 0) > 0
    )):
        # The existing hand still witnesses harvest permission. /dig selects the named instance.
        return tool, ""
    receipt_pick = yield from _equip_mining_pick(ex, state, inv, allowed)
    if tool is not None:
        tool = select_conservation_pick(state, name, allowed, minimum=1, guarded=guarded)
    if tool is None and (guarded or allowed != STONE_OR_BETTER_PICKS):
        from .ore_ledger import required_picks_for_ore

        # §4.2 can select a different tool even after /equip. Pin the confirmed pick.
        held = state.inventory.get("held") or {}
        tool = bare(held.get("name")) or receipt_pick
        required = required_picks_for_ore(name)
        if (tool not in allowed or stack_remaining_durability(held) == 0
                or (required and tool not in required)):
            raise MiningToolUnavailable("开凿前未确认可用的允许镐")
        card_hit("C-1062", f"受限开凿显式指定已确认的 {tool}，不让网关自动切镐")
    return tool, receipt_pick


def prepare_mining_pick(ex: Executor, state: State, *,
                        allowed: frozenset[str] = STONE_OR_BETTER_PICKS,
                        stop_on: Callable[[], tuple[str, ...]] | None = None) -> Generator[dict, None, str]:
    return (yield from _equip_mining_pick(ex, state, state.refresh_inventory(ex.client), allowed, stop_on=stop_on))


def _equip_mining_pick(ex: Executor, state: State, inv: dict, allowed: frozenset[str], *,
                       stop_on: Callable[[], tuple[str, ...]] | None = None) -> Generator[dict, None, str]:
    # With automatic /dig this guards the harvest tier, not the tool the gateway will use.
    pick = _best_allowed_pick(state, allowed)
    if pick is None:
        raise MiningToolUnavailable("挖掘前检查背包缺石镐或更好的镐" if allowed == STONE_OR_BETTER_PICKS
                                    else "挖掘前缺所需等级的镐")
    if bare((inv.get("held", state.st.get("held")) or {}).get("name")) == pick:
        return pick
    result = ex.equip(pick, "hand", stop_on=stop_on()) if stop_on is not None else ex.equip(pick, "hand")
    yield rec("equip", result, item=pick)
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("interrupted: 探矿装备被中断或切换维度")
    inv = state.refresh_inventory(ex.client)
    if not state.count(pick) or (
            "held" in inv and bare((inv.get("held") or {}).get("name")) != pick):
        raise Replan(f"挖掘前装备 {pick} 后手持未确认")
    equipped = result.get("held", result.get("equipped"))
    return bare(equipped.get("name") if isinstance(equipped, Mapping) else equipped)


def _cut_allowed_picks(
    state: State, name: str, cell: Cell, allowed: frozenset[str], status: Mapping[str, Any],
) -> frozenset[str]:
    from .ore_ledger import record_ore_observations, required_picks_for_ore

    required = required_picks_for_ore(name)
    if not required:
        return allowed
    picks = allowed.intersection(required)
    if _best_allowed_pick(state, picks) is None:
        record_ore_observations(state, ({"name": name, "pos": cell},), origin=status)
        card_hit("C-237", "记录并保留超出当前镐级的开凿目标")
        raise MineStepUnsafe("cut", f"探矿保留矿块 {name}，改试其他方向")
    return picks


def _require_mining_pick(
    ex: Executor, state: State, status: Mapping[str, Any], allowed: frozenset[str], receipt_pick: str,
) -> None:
    inv = state.refresh_inventory(ex.client)
    held = inv.get("held", status.get("held"))
    if isinstance(held, Mapping):
        pick = bare(held.get("name"))
        durability = held.get("durability")
        if isinstance(durability, (list, tuple)) and durability and type(durability[0]) is int and durability[0] <= 0:
            raise MiningToolUnavailable("探矿开凿前手持的镐已耗尽")
    else:
        # An equip receipt is evidence only if neither observation exposes the hand.
        pick = receipt_pick if "held" not in inv and "held" not in status else ""
    if pick not in allowed or not state.count(pick):
        raise MiningToolUnavailable("探矿开凿前未确认手持所需等级的可用镐")


def _footing_blocks(
    ex: Executor, cell: Cell, *, force: bool = False, blocks: Mapping[Cell, dict] | None = None,
    max_age_s: float | None = None,
) -> tuple[dict, dict, dict]:
    x, y, z = cell
    floor, head = (x, y - 1, z), (x, y + 1, z)
    blocks = mining_blocks(ex, (floor, cell, head), force=force, snapshot=blocks, max_age_s=max_age_s)
    return blocks.get(floor) or {}, blocks.get(cell) or {}, blocks.get(head) or {}


def _footing_names(blocks: tuple[dict, dict, dict], *, surface: bool = False) -> tuple[str, str, str]:
    floor, feet, head = blocks

    def clearance(block: dict) -> str:
        name = _dry_name(block)
        return "air" if surface and name == "snow" and _thin_snow(block) else name

    return _dry_name(floor), clearance(feet), clearance(head)


def _footing(ex: Executor, cell: Cell, *, force: bool = False, blocks: Mapping[Cell, dict] | None = None,
             max_age_s: float | None = None, surface: bool = False) -> tuple[str, str, str]:
    return _footing_names(_footing_blocks(ex, cell, force=force, blocks=blocks, max_age_s=max_age_s),
                          surface=surface)


def _safe_footing(footing: tuple[str, str, str], solid: frozenset[str], *, allow_cover: bool = False) -> bool:
    support, feet, head = footing
    clear = _CLEAR_WITH_COVER if allow_cover else _CLEAR_AIR
    return support in solid and feet in clear and head in clear


def dry_footing(ex: Executor, cell: Cell, solid: frozenset[str], *, force: bool | None = None,
                blocks: Mapping[Cell, dict] | None = None, max_age_s: float | None = None,
                allow_cover: bool = False, surface: bool = False) -> bool:
    """Check solid support and dry clearance; only opt-in stances admit passable cover."""
    if surface:
        solid = solid | {"snow_block"}
    return _safe_footing(_footing(ex, cell, force=max_age_s is None if force is None else force,
                                  blocks=blocks, max_age_s=max_age_s, surface=surface),
                         solid, allow_cover=allow_cover or surface)


def covered_work_footing(ex: Executor, cell: Cell, *, blocks: tuple[dict, dict, dict] | None = None) -> bool:
    """Check the current grounded tread, not a prospective landing."""
    if blocks is None:
        blocks = _footing_blocks(ex, cell, force=True)
    if _safe_footing(_footing_names(blocks), _COVERED_FLOOR):
        return True

    def admissible(block, floor):
        name = _dry_name(block)
        if name in _UNREAD_FOOTING:
            return True
        if floor:
            info = BLOCK_TABLE.get(name)
            return (info is not None and info.collision == "block" and not info.fluid and not info.danger
                    and is_safe_solid_floor(block))
        return name in _CLEAR_AIR or (name in _COVERED_CLEARABLE and block.get("diggable") is not False)

    if not all(admissible(block, i == 0) for i, block in enumerate(blocks)):
        return False
    x, y, z = cell
    for i, block in enumerate(blocks):
        if _dry_name(block) in _UNREAD_FOOTING:
            if not admissible(observe_block(ex, (x, y + i - 1, z), force=True), i == 0):
                return False
    card_hit("C-1585", "当前覆盖矿道按干燥实体或重读仍未确认的站位继续作业")
    return True


def _local_craft_planks(state: State, *, make_table: bool, make_sticks: bool) -> dict[str, int] | None:
    """Plan same-species batches for the table (first) and sticks."""
    if not (make_table or make_sticks):
        return {}
    planks = _ingredient_items("#planks")
    held = {item: state.count(item) for item in planks}
    possible = {
        item: held[item] + RECIPES[item].output * sum(
            state.count(source) for source in _ingredient_items(RECIPES[item].ingredients[0][0])
        )
        for item in planks
    }
    best = None
    best_batches = math.inf
    table_woods = tuple(p for p in planks if possible[p] >= 4) if make_table else (None,)
    stick_woods = tuple(p for p in planks if possible[p] >= 2) if make_sticks else (None,)
    for table_plank in table_woods:
        for stick_plank in stick_woods:
            need = {table_plank: 4} if table_plank else {}
            if stick_plank:
                need[stick_plank] = need.get(stick_plank, 0) + 2
            if any(possible[p] < qty for p, qty in need.items()):
                continue
            goals = {p: qty for p, qty in need.items() if held[p] < qty}
            batches = sum(math.ceil((qty - held[p]) / RECIPES[p].output) for p, qty in goals.items())
            if batches < best_batches:
                best, best_batches = goals, batches
                if not batches:
                    return best
    return best


def _night_local_craft_safe(state: State, st: Mapping, *, clear_dist: float) -> bool:
    from .night_shelter import is_night_shelter_window, safe_for_night_work, shelter_at_stance

    pos = st.get("pos")
    return (
        isinstance(pos, (list, tuple)) and len(pos) == 3
        and all(type(value) in (int, float) and math.isfinite(value) for value in pos)
        and st.get("on_ground") is True and not st.get("dimension_changing") and "health" in st
        and is_night_shelter_window(st) and state.world_scope()[0] == "overworld"
        and safe_for_night_work(state, st, clear_dist=clear_dist, min_hp=10.0)
        and not state.get_recent_hurt(max_age_s=5.0)
        and not state.is_in_sealed_shelter() and shelter_at_stance(state, st) is None
    )


def _has_usable_stone_or_better(state: State) -> bool:
    inv = state.inventory or {}
    for stack in chain(inv.get("items") or (), (inv.get("offhand"), inv.get("held"))):
        if (isinstance(stack, Mapping) and bare(stack.get("name")) in STONE_OR_BETTER_PICKS
                and stack.get("count", 1) > 0
                and ((life := stack_remaining_durability(stack)) is None or life > 0)):
            return True
    return False


def night_mine_pick_ready(state: State, st: Mapping) -> bool:
    """Check night dispatch without guessing a mine from depth or assuming a worksite."""
    from .mine_return import is_in_known_mine

    return (
        _night_local_craft_safe(state, st, clear_dist=10.0)
        and is_in_known_mine(state, st["pos"], require_record=True)
        and not _has_usable_stone_or_better(state)
        and not craft_window_backoff_reason(state, "stone_pickaxe")
        and sum(state.count(item) for item in _STONE_RECIPE_MATERIALS) >= 3
        and (state.count("stick") >= 2 or (
            not craft_window_backoff_reason(state, "stick")
            and (state.count("bamboo") >= 2
                 or _local_craft_planks(state, make_table=False, make_sticks=True) is not None)
        ))
    )


def _night_local_furnace_stock_ready(state: State, st: Mapping) -> bool:
    return (
        _night_local_craft_safe(state, st, clear_dist=12.0)
        and state.count("furnace") == 0
        and not craft_window_backoff_reason(state, "furnace")
        and sum(state.count(item) for item in _FURNACE_MATERIALS) >= 8
    )


def _night_stand_cells(pos: Sequence[float]) -> tuple[Cell, Cell, Cell]:
    x, y, z = feet = block_cell(pos)
    return (x, y - 1, z), feet, (x, y + 1, z)


def _night_dry_stand(
    cells: tuple[Cell, Cell, Cell], read_block: BlockReader,
) -> bool:
    floor, feet, head = cells
    for cell, fits in ((floor, is_safe_solid_floor), (feet, is_clear_space), (head, is_clear_space)):
        block = read_block(cell)
        if not isinstance(block, Mapping) or block.get("partial") or matches_fluid(block):
            return False
        name = bare(block.get("name")).strip()
        if name in ("", "unknown", OCCLUDED, "void_air") or not fits(block):
            return False
        if name == "snow" and not _thin_snow(block) and cell != floor:
            return False
    return True


def night_local_furnace_ready(state: State, st: Mapping, *, read_block: BlockReader | None = None) -> bool:
    """Check stock, status and a positively observed dry footprint before dispatch."""
    if not _night_local_furnace_stock_ready(state, st):
        return False
    if read_block is None:
        cache = voxel_cache_for(state)
        dim = state.world_scope()[0]
        read_block = lambda cell: cache.peek_block(cell, dimension=dim, require_snapshot=True)
    try:
        return _night_dry_stand(_night_stand_cells(st["pos"]), read_block)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return False


def try_craft_spare_stone_pick(
    ex: Executor, state: State, *, reserved_columns: Collection[tuple[int, int]] = (),
    surface_spare: bool = False, can_carve: bool = False, preemptive: bool = False,
    replace_worn: bool = False, night_local: bool = False,
    on_carve: Callable[[], None] | None = None,
) -> Generator[dict, None, bool]:
    if night_local:
        return (yield from _try_craft_night_gear(ex, state, "stone_pickaxe"))
    return (yield from _try_craft_spare_pick(
        ex, state, "stone_pickaxe", reserved_columns=reserved_columns, surface_spare=surface_spare,
        can_carve=can_carve, preemptive=preemptive,
        replace_worn=replace_worn, on_carve=on_carve,
    ))


def try_craft_night_furnace(ex: Executor, state: State) -> Generator[dict, None, bool]:
    """Craft one furnace at the current night stance, with no travel or excavation."""
    return (yield from _try_craft_night_gear(ex, state, "furnace"))


def restock_conservation_pick(
    ex: Executor, state: State, *, reserved_columns: Collection[tuple[int, int]],
) -> Generator[dict, None, bool]:
    try:
        restocked = yield from try_craft_spare_stone_pick(
            ex, state, reserved_columns=reserved_columns, can_carve=True, preemptive=True,
        )
    except CraftSlotUnavailable:
        # This is a wear optimization; callers still check the cut and return budgets.
        card_hit("C-1089", "背包无法腾格，跳过可选石镐补造并按现有耐久重新预算")
        return False
    if restocked:
        card_hit("C-491", "廉价镐余量不足时井下补石镐，避免切回铁级镐")
    return restocked


def try_craft_spare_iron_pick(
    ex: Executor, state: State, *, reserved_columns: Collection[tuple[int, int]], can_carve: bool,
    replace_worn: bool = False,
) -> Generator[dict, None, bool]:
    return (yield from _try_craft_spare_pick(
        ex, state, "iron_pickaxe", reserved_columns=reserved_columns, can_carve=can_carve,
        replace_worn=replace_worn,
    ))


def _same_spare_pick_context(
    ex: Executor, state: State, scope: tuple[str, int, int], connection: int, epoch: int,
) -> bool:
    return (state.world_scope() == scope and state.connection_epoch == connection
            and ex._preempt_epoch == epoch and (state.safety_intent or {}).get("severity") != "urgent")


def _spare_pick_stance_safe(state: State, st: dict) -> bool:
    from .night_shelter import hostile_clear

    return (bool(st.get("pos")) and st.get("ready") is not False and st.get("alive") is not False
            and st.get("on_ground") is True and not state.in_safe_mode and not state.is_in_sealed_shelter()
            and not any(st.get(key) for key in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
            and hostile_clear(st, 8.0))


def restore_spare_pick_stance(
    ex: Executor, state: State, st: dict, origin: Cell, *, scope: tuple[str, int, int], connection: int,
    epoch: int, phase: str,
) -> Generator[dict, None, dict]:
    """Try one exact return after nearby drift; once attempted, don't let a caller repeat it."""
    pos = st.get("pos")
    if not pos or (cell := block_cell(pos)) == origin:
        return st

    def safe(now: dict) -> bool:
        return (_spare_pick_stance_safe(state, now)
                and _same_spare_pick_context(ex, state, scope, connection, epoch))

    home = [origin[0] + 0.5, origin[1], origin[2] + 0.5]
    if (abs(cell[1] - origin[1]) > 3 or math.dist(pos, home) > 4.0 or not safe(st)
            or not dry_footing(ex, origin, SOLID_SUPPORT, allow_cover=True)
            or not safe(state.st)):
        return st

    reason = "spare_pick_return"
    card_hit("C-964", f"{phase}偏离原脚格，尝试短距回位")
    move_error = None
    try:
        result = ex.move_to(pos=home, rng=0, timeout=8.0, stop_on=("hurt", "death"), retries=0)
    except (ApiError, Replan) as err:
        code, extra = failure(err)
        yield rec("move_to", pos=home, reason=reason, error_code=code)
        if (code not in (*NAV_FAIL_CODES, "timeout", "read_timeout") or "抢占" in str(err)
                or extra.get("dimension_changed") or extra.get("cause") in ("hurt", "death")):
            raise
        move_error = err
    else:
        yield rec("move_to", result, pos=home, reason=reason)
        if cause := result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan(f"{phase}回位被打断或切换维度") from ApiError("interrupted", str(cause))
    st = state.refresh_status(ex.client, max_age_s=0)
    if (not safe(st) or block_cell(st["pos"]) != origin
            or not dry_footing(ex, origin, SOLID_SUPPORT, allow_cover=True)):
        raise Replan(f"{phase}未确认安全回到原站位") from move_error
    return st


def _try_craft_spare_pick(
    ex: Executor, state: State, pick: str, *, reserved_columns: Collection[tuple[int, int]],
    surface_spare: bool = False, can_carve: bool = False, preemptive: bool = False,
    replace_worn: bool = False,
    on_carve: Callable[[], None] | None = None,
) -> Generator[dict, None, bool]:
    """Make one pick at the current stance; reclaim only a table placed for this craft."""
    from .mine_return import _table_route_columns, is_underground_in_mine
    from .workstations import TEMP_STATION_PASSABLE, TempStationUnavailable, temp_station, temp_station_site

    state.refresh_inventory(ex.client)
    before = state.count(pick)
    iron = pick == "iron_pickaxe"
    if craft_window_backoff_reason(state, pick):
        return False
    if not iron and not (preemptive or replace_worn) and before != int(surface_spare):
        return False
    if iron:
        if (state.count("iron_ingot") < IRON_PICK_INGOTS or not permits_iron_pick_replacement(state)
                or not (replace_worn or is_underground_in_mine(ex, state))):
            return False
    elif sum(state.count(item) for item in _STONE_RECIPE_MATERIALS) < 3:
        return False
    if preemptive and not is_underground_in_mine(ex, state):
        return False
    origin = block_cell(state.pos)
    scope, connection, epoch = state.world_scope(), state.connection_epoch, ex._preempt_epoch

    def work_stance(st: dict | None = None) -> dict | None:
        if st is None:
            st = state.refresh_status(ex.client, max_age_s=0)
        if not _same_spare_pick_context(ex, state, scope, connection, epoch):
            raise Replan("井下补镐时会话变化或被安全层抢占")
        if not _spare_pick_stance_safe(state, st) or block_cell(st["pos"]) != origin:
            return None
        footing = _footing(ex, origin, force=True)
        if not _safe_footing(footing, SOLID_SUPPORT, allow_cover=True):
            return None
        if not _safe_footing(footing, SOLID_SUPPORT):
            card_hit("C-668", "补镐放行脚下有实底的干燥地被，继续原地使用工位")
        return st

    def table_at(st: dict, cell: Cell, snapshot=None) -> bool:
        return (mining_names(ex, (cell,), force=True, snapshot=snapshot)[cell] == _TABLE
                and can_reach_block(ex, st, cell, reach=TEMP_STATION_REACH,
                                    passable=TEMP_STATION_PASSABLE, reject_waterlogged=True))

    st = work_stance()
    if st is None:
        return False
    table = None
    cooled_table = False
    cells = _nearby_work_tables(ex, st)
    snapshot = section_mining_blocks(ex, cells, force=True, need_props=False)
    for cell in cells:
        if table_at(st, cell, snapshot):
            if craft_table_cooling(state, cell):
                cooled_table = True
                if not iron:
                    card_hit("C-307", "补石镐跳过仍在冷却的工作台")
                continue
            table = cell
            break
    if surface_spare and ((table is None and not cooled_table) or is_underground_in_mine(ex, state)):
        return False

    make_table = table is None and state.count(_TABLE) == 0
    planks = _local_craft_planks(state, make_table=make_table, make_sticks=state.count("stick") < 2)
    if planks is None:
        return False
    # A table may borrow open route space, but siting must not cut a planned stair or its return wall.
    protected = set()
    if table is None and can_carve:
        columns = set(reserved_columns) | _table_route_columns(state)
        x, y, z = origin
        protected.update((x + dx, y + dy, z + dz) for dx, dz in CARDINALS for dy in (0, 1)
                         if (x + dx, z + dz) in columns)

    def available(cell: Cell) -> bool:
        return cell not in protected or mining_name(ex, cell, force=True) in _CLEAR_AIR

    class WorksiteChanged(Replan):
        pass

    def check_worksite(table_pos: Cell | None = None) -> None:
        now = work_stance()
        if now is None or (table_pos is not None and not table_at(now, table_pos)):
            raise WorksiteChanged("井下补镐期间站位或工作台已变化")

    def ensure_space(item: str, table_pos: Cell | None = None) -> Generator[dict, None, None]:
        with closing(drop_junk_in_place(ex, state, target_slots=1)) as flow:
            for action in flow:
                yield action
                check_worksite(table_pos)
        if empty_slot_count(state) == 0:
            yield from clear_craft_slot_before_request(
                ex, state, item, state.inventory, can_clear=True,
                check_safety=lambda: check_worksite(table_pos), target_slots=1,
            )
        if empty_slot_count(state):
            card_hit("C-801", f"井下补镐合成 {item} 前就地清出空槽")

    def craft_here(item: str, qty: int, *, table_pos: Cell | None = None) -> Generator[dict, None, None]:
        if craft_window_backoff_reason(state, item):
            raise WorksiteChanged()
        check_worksite(table_pos)
        state.refresh_inventory(ex.client)
        if empty_slot_count(state) == 0:
            yield from ensure_space(item, table_pos)
        yield from craft_recipe(
            ex, state, item, goal_qty=qty, table_pos=table_pos, check_request=lambda: check_worksite(table_pos),
        )

    reclaiming = False

    def craft_at_table(cell: Cell) -> Generator[dict, None, bool]:
        nonlocal reclaiming
        if state.count("stick") < 2:
            yield from craft_here("stick", 2, table_pos=cell)
        state.refresh_inventory(ex.client)
        # A station recess can break the last cheap pick.
        count = state.count(pick)
        yield from craft_here(pick, count + 1, table_pos=cell)
        crafted = state.count(pick) > count
        if crafted and surface_spare and table is None:
            card_hit("C-307", "地表补备用石镐改用就地放置的工作台")
        reclaiming = table is None
        return crafted

    def work() -> Generator[dict, None, bool]:
        if (table is None and (make_table or planks)
                and temp_station_site(ex, state, st, excavate=can_carve, available=available) is None):
            return False
        for item, qty in planks.items():
            yield from craft_here(item, qty, table_pos=table)
        if table is not None:
            return (yield from craft_at_table(table))
        now = work_stance()
        if now is None:
            raise WorksiteChanged()
        return (yield from temp_station(
            ex, state, now, work=craft_at_table, reuse=False, excavate=can_carve,
            available=available, check=check_worksite, ensure_space=lambda: ensure_space(_TABLE),
            on_carve=on_carve,
        ))

    try:
        with closing(work()) as flow:
            while True:
                try:
                    action = next(flow)
                except StopIteration as done:
                    crafted = bool(done.value)
                    break
                if replace_worn and can_carve and action.get("reason") == "temp_station_site":
                    dug = bare((action.get("result") or {}).get("dug"))
                    if dug and dug not in TEMP_STATION_PASSABLE:
                        card_hit("C-923", f"矿道原地补造 {pick} 时挖开侧壁工作台龛位")
                yield action
                # temp_station guards cleanup itself. It can leave us off the
                # original tread after the last pickup; recheck once it finishes.
                if not reclaiming:
                    check_worksite()
    except (TempStationUnavailable, WorksiteChanged):
        return False
    except (ApiError, Replan) as err:
        if isinstance(err, CraftSlotUnavailable) or failure(err)[0] not in _WORKSITE_FAILURES:
            raise
        if iron:
            raise MiningToolUnavailable("井下补造铁镐失败，停止开凿以保留铁镐耐久") from err
        return False

    now = None
    if reclaiming:
        now = yield from restore_spare_pick_stance(
            ex, state, state.refresh_status(ex.client, max_age_s=0), origin, scope=scope,
            connection=connection, epoch=epoch, phase="井下补镐拆台",
        )
    return crafted and work_stance(now) is not None


def _nearby_work_tables(ex: Executor, st: dict) -> list[Cell]:
    nearby = ex.client.find_blocks(types=[_TABLE], radius=math.ceil(TEMP_STATION_REACH + EYE_HEIGHT_STANDING), limit=8)
    rows = sorted(nearby.get("blocks") or (), key=lambda row: eye_to_block_dist(st, row["pos"]))
    return [block_cell(row["pos"]) for row in rows]


def _try_craft_night_gear(
    ex: Executor, state: State, target: str,
) -> Generator[dict, None, bool]:
    """Never travel, clear cover, carve a recess or clear an inventory slot for this craft."""
    from .mine_return import is_in_known_mine
    from .workstations import TempStationUnavailable, temp_station, temp_station_site

    pick = target == "stone_pickaxe"
    ready = night_mine_pick_ready if pick else _night_local_furnace_stock_ready
    materials, required = (_STONE_RECIPE_MATERIALS, 3) if pick else (_FURNACE_MATERIALS, 8)
    clear_dist = 10.0 if pick else 12.0

    def fresh_inventory() -> dict:
        state.invalidate_inventory()
        return state.refresh_inventory(ex.client)

    fresh_inventory()
    start = state.refresh_status(ex.client, max_age_s=0)
    if not ready(state, start):
        card_hit("C-285", f"夜间就地合成 {target} 前安全或材料复核不通过")
        raise Replan(f"夜间就地合成 {target} 的安全、矿道或材料条件已变化")
    cells = _night_stand_cells(start["pos"])
    _, origin, _ = cells
    scope, epoch, preempt_epoch = state.world_scope(), state.connection_epoch, ex._preempt_epoch
    dim = scope[0]
    health = start["health"]

    class WorksiteLost(Exception):
        """The current stance lacks the dry footprint or reachable local table required."""

    def checked_stance(now: dict | None = None) -> tuple[dict, dict[Cell, dict]]:
        nonlocal health
        if now is None:
            now = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or state.connection_epoch != epoch or not _same_world(start, now)
                or ex._preempt_epoch != preempt_epoch or (state.safety_intent or {}).get("severity") == "urgent"
                or not _night_local_craft_safe(state, now, clear_dist=clear_dist)
                or block_cell(now["pos"]) != origin or now["health"] < health
                or (pick and not is_in_known_mine(state, now["pos"], require_record=True))):
            card_hit("C-285", f"夜间就地合成 {target} 期间站位或安全条件变化")
            raise Replan("夜间就地作业期间会话、站位或安全状态变化")
        health = now["health"]
        blocks = mining_blocks(ex, cells, state=state, dimension=dim, force=True)
        if not _night_dry_stand(cells, blocks.get):
            card_hit("C-285", f"夜间就地合成 {target} 未确认干燥实底及净空")
            raise WorksiteLost()
        return now, blocks

    def table_at(st: dict, cell: Cell, blocks: dict[Cell, dict]) -> bool:
        if eye_to_block_dist(st, cell) > TEMP_STATION_REACH or craft_table_cooling(state, cell):
            return False
        block = mining_block(ex, cell, dimension=dim, force=True)
        return (
            bare(block.get("name")) == _TABLE and not matches_fluid(block)
            and can_reach_block(ex, st, cell, reach=TEMP_STATION_REACH, passable=_CLEAR_AIR,
                                reject_waterlogged=True, cache=blocks,
                                read_block=lambda p: mining_block(ex, p, dimension=dim, force=True))
        )

    def check_stock() -> None:
        if (_has_usable_stone_or_better(state) if pick else state.count(target) > 0):
            raise Replan(f"已获得 {target} 或替代镐，不再需要夜间补造")
        if (sum(state.count(item) for item in materials) < required
                or craft_window_backoff_reason(state, target)):
            raise Replan(f"夜间就地合成 {target} 的库存或合成窗口已变化")

    def no_slot_clear() -> None:
        raise Replan("夜间就地造台前背包已满，不能原地腾格")

    def craft_here(item: str, qty: int, *, table_pos: Cell | None = None) -> Iterator[dict]:
        inv = fresh_inventory()
        while (before := state.count(item)) < qty:
            check_stock()
            st, blocks = checked_stance()
            if table_pos is not None and not table_at(st, table_pos, blocks):
                raise WorksiteLost()
            bag = craft_bag_counts(state, inv)
            if craft_window_backoff_reason(state, item) or not has_craft_materials(item, bag):
                raise Replan(f"夜间就地合成 {item} 前材料或合成窗状态已变化")
            if _craft_needs_empty_slot(item, inv):
                yield from clear_craft_slot_before_request(ex, state, item, inv, can_clear=False)
            try:
                receipt = craft_once(ex, state, item, before, bag, table_pos=table_pos)
            except Replan as err:
                yield rec("craft", item=item, count=1, error_code=failure(err)[0])
                raise
            yield rec("craft", receipt, item=item, count=1)
            if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                raise Replan(f"夜间就地合成 {item} 被打断")
            inv = fresh_inventory()
            for _ in range(5):
                if state.count(item) > before:
                    break
                time.sleep(0.05)
                inv = fresh_inventory()
            if state.count(item) <= before:
                raise Replan(f"夜间就地合成 {item} 未确认背包到账")

    before = state.count(target)

    def craft_at_table(cell: Cell) -> Generator[dict, None, bool]:
        if pick and state.count("stick") < 2:
            yield from craft_here("stick", 2)
        yield from craft_here(target, before + 1, table_pos=cell)
        return state.count(target) > before

    def work() -> Generator[dict, None, bool]:
        st, blocks = checked_stance(start)
        table = next((cell for cell in _nearby_work_tables(ex, st) if table_at(st, cell, blocks)), None)
        make_table = table is None and state.count(_TABLE) == 0
        planks = _local_craft_planks(
            state, make_table=make_table, make_sticks=pick and state.count("stick") < 2 and state.count("bamboo") < 2,
        )
        if planks is None or (make_table and craft_window_backoff_reason(state, _TABLE)):
            return False
        if table is None and (make_table or planks) and temp_station_site(ex, state, st, excavate=False) is None:
            return False
        for item, qty in planks.items():
            yield from craft_here(item, qty)
        if table is not None:
            return (yield from craft_at_table(table))
        fresh_inventory()
        check_stock()
        st, _ = checked_stance()
        return (yield from temp_station(
            ex, state, st, work=craft_at_table, reuse=False, excavate=False,
            check=checked_stance, ensure_space=no_slot_clear,
        ))

    try:
        with closing(work()) as flow:
            while True:
                try:
                    yield next(flow)
                except StopIteration as done:
                    if not done.value:
                        return False
                    break
                checked_stance()
    except (TempStationUnavailable, WorksiteLost):
        return False
    except EnvBlocked as err:
        if err.missing_predicate != "station_ready:crafting_table":
            raise
        return False
    except (ApiError, Replan) as err:
        if failure(err)[0] not in _WORKSITE_FAILURES | {"not_loaded", "not_ready", "occupied", "out_of_range"}:
            raise
        return False

    card_hit("C-285", f"夜间就地合成 {target} 已确认实收")
    return True


def _recenter_stance(ex: Executor, state: State, dest: list[float], *, landing: bool = False
                     ) -> Generator[dict, None, dict]:
    # §4.1: a precise receipt is not a grounded status.
    reason = "stair_land_realign" if landing else "stair_realign"
    rng, timeout = (0.35, 4.0) if landing else (0, 6.0)
    try:
        result = ex.move_to(pos=dest, rng=rng, timeout=timeout, retries=0)
    except Replan as err:
        code, _ = failure(err)
        if code not in (*NAV_FAIL_CODES, "timeout", "read_timeout") or "抢占" in str(err):
            raise
        yield rec("move_to", pos=dest, reason=reason, timeout=timeout, error_code=code)
    else:
        yield rec("move_to", result, pos=dest, reason=reason, timeout=timeout)
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("探矿阶梯回正被打断或切换维度")
    return state.refresh_status(ex.client, max_age_s=0)


def recenter_for_dig(ex: Executor, point: list[float], *,
                     stop_on: tuple[str, ...] = ("hurt", "death")) -> Generator[dict, None, None]:
    """Bounded same-cell move before retrying an unconfirmed cut (§4.1–4.2)."""
    try:
        result = ex.move_to(pos=point, rng=0, timeout=3, retries=0, stop_on=stop_on)
    except Replan as err:
        yield rec("move_to", pos=point, reason="dig_position_resync", error_code=failure(err)[0])
        raise
    yield rec("move_to", result, pos=point, reason="dig_position_resync")
    if cause := result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("凿阶回中被打断或切换维度") from ApiError("interrupted", str(cause))


def mine_step(ex: Executor, state: State, pos: Sequence[int], *,
              allowed_picks: frozenset[str] = STONE_OR_BETTER_PICKS,
              solid: frozenset[str] = SOLID_SUPPORT,
              collect_ores: Collection[str] | None = None,
              before_dig: BeforeMiningDig | None = None,
              after_dig: Callable[[], Generator[dict, None, Any]] | None = None,
              after_step: Callable[[dict], Any] | None = None,
              plug_caves: bool = True,
              known_air: Collection[Sequence[int]] = (),
              spare_pick_reserved: Collection[tuple[int, int]] | None = None,
              before_action: Callable[[dict, Cell | None], None] | None = None,
              strict: bool = False,
              recenter_unconfirmed: bool = False,
              dig_resync_stances: set[Cell] | None = None,
              surface: bool = False,
              ground_cover: bool = False,
              gravity_cuts: bool = False,
              explicit_pick: bool = False,
              allow_entry_reanchor: bool = False,
              covered_origin: bool = False,
              ) -> Generator[dict, None, tuple[list[float] | None, Any]]:
    """Descend one column and pass the confirmed landing status to after_step.

    The per-cut after_dig guard can still stop before descent with (None, evidence).
    Otherwise return the landing waypoint and the optional after_step observation.
    Safety preemption records a grounded landing via after_step before interrupting.
    Spare-pick recovery is opt-in; supplied columns must stay open for travel.
    With a target list, only those ores request collection during the cuts.
    before_dig(cell) may yield; only False vetoes with MineStepUnsafe("budget").
    Guarded cuts do not collect drops, seal caves, or craft spare picks.
    An unconfirmed cut may be retried once at the original stance, with a fresh budget check.
    recenter_unconfirmed requires a precise move within the original footing before that retry.
    Iron prospecting shares dig_resync_stances with its branches to spend at most one move per footing.
    before_action(status, cell) runs just before a cut; cell is None before descent.
    Strict covered descent requires that hook and never repositions or collects during cutting.
    surface admits dry cover and full snow blocks only for a caller's surface entry treads.
    ground_cover admits dry, diggable low cover in cuts and above the top cut.
    gravity_cuts allows dry sand and gravel in the cut column under a stable roof only.
    explicit_pick uses the prepared pick instead of gateway auto-selection for a guarded cut.
    An opted-in caller must choose a new column on MineStepUnsafe(reason="entry_reanchored").
    covered_origin relaxes only the already grounded origin; the new landing stays strict.
    """
    if len(pos) != 3 or any(type(axis) is not int for axis in pos):
        raise Replan("阶梯落点需要三个整数坐标")
    if strict and before_action is None:
        raise ValueError("strict mining requires a worksite guard")
    if explicit_pick and not (strict or before_dig is not None):
        raise ValueError("explicit mining pick requires a guarded cut")
    x, y, z = pos
    start = state.refresh_status(ex.client, max_age_s=0)
    if not surface and start.get("nearest_hostile"):
        from .mine_spider import defend_during_mining

        start = yield from defend_during_mining(ex, state, start)
    origin = (cx, cy, cz) = block_cell(start.get("pos") or state.pos)
    landing = (x, y, z)
    dest = [x + 0.5, float(y), z + 0.5]
    above_landing = (x, y + 1, z)
    scope = state.world_scope()
    guarded = before_dig is not None
    restricted = guarded or strict
    cover_names = SURFACE_MINE_COVER if surface else _GROUND_CUT_NAMES if ground_cover else ()
    stance_solid = solid | {"snow_block"} if surface else solid
    cut_connection, cut_epoch = state.connection_epoch, ex._preempt_epoch
    can_restock = not restricted and spare_pick_reserved is not None and "stone_pickaxe" in allowed_picks

    def spare_columns() -> set[tuple[int, int]]:
        return {*(spare_pick_reserved or ()), (x, z), (2 * cx - x, 2 * cz - z)}

    spare_attempted = False

    corrected = False
    resync_before_retry = recenter_unconfirmed or dig_resync_stances is not None

    def cell_at(status: dict) -> Cell | None:
        return block_cell(status["pos"]) if status.get("pos") else None

    def dry_same_world(status: dict) -> bool:
        return (_same_world(start, status) and state.world_scope() == scope
                and bool(status.get("pos")) and not (
                    status.get("in_water") or status.get("submerged")
                    or status.get("in_lava") or status.get("in_vehicle")
                ))

    def await_ground(status: dict, *, started_at: float | None = None,
                     stop: Callable[[dict], bool] | None = None) -> dict:
        # A range=1 move can return during the last block of the fall (API §4.1).
        deadline = (monotonic() if started_at is None else started_at) + 0.3
        for _ in range(3):
            if (status.get("on_ground") is not False or not dry_same_world(status)
                    or (stop is not None and stop(status))
                    or monotonic() + 0.08 >= deadline):
                break
            time.sleep(0.08)
            status = state.refresh_status(ex.client, max_age_s=0)
        return status

    def grounded_at(status: dict, cell: Cell) -> bool:
        return status.get("on_ground") is True and cell_at(status) == cell and dry_same_world(status)

    def centered(status: dict) -> bool:
        px, _, pz = status["pos"]
        return math.hypot(px - (cx + 0.5), pz - (cz + 0.5)) <= 0.35

    def guarded_status_ok(status: dict) -> bool:
        return (dry_same_world(status) and not status.get("on_fire")
                and ex._preempt_epoch == cut_epoch and (state.safety_intent or {}).get("severity") != "urgent")


    def origin_footing(
        *, force: bool = False, recovering: bool = False, cleared_feet: bool = False,
    ) -> tuple[bool, tuple[str, str, str]]:
        # Thin snow and passable cover can occupy a valid origin, even for a non-surface cut.
        blocks = _footing_blocks(ex, origin, force=force, max_age_s=None if force else MINING_PROBE_MAX_AGE_S)
        footing = _footing_names(blocks, surface=True)
        safe = _safe_footing(footing, stance_solid, allow_cover=True)
        if not safe and covered_origin and grounded_at(state.st, origin) and not cleared_feet:
            safe = covered_work_footing(ex, origin, blocks=blocks)
        if cleared_feet:
            safe = safe and _dry_name(blocks[1]) in _CLEAR_AIR
        if safe and recovering and not _safe_footing(_footing_names(blocks), solid):
            card_hit("C-1109", "回中或回正放行起步已允许的干燥覆被脚格")
        return safe, footing

    def diagnostic(phase: str, expected: Cell, status: dict, blocks: tuple[str, ...] = ()) -> str:
        support, clearance = (blocks[0], blocks[1:]) if blocks else (None, ())
        return (f"{phase} expected={expected} actual={cell_at(status)} on_ground={status.get('on_ground')} "
                f"support={support!r} clearance={clearance} "
                f"world={status.get('dimension')} dry_same_world={dry_same_world(status)}")

    def check_column(status: dict, column: _ColumnSnapshot, phase: str, *, cleared: bool = False,
                     stage: str = "cut", expected: Cell = origin) -> None:
        if not _safe_column(column, solid, pos, cleared=cleared, surface=surface, ground_cover=ground_cover,
                            gravity_cuts=gravity_cuts):
            detail = diagnostic(phase, expected, status, column[0])
            message = f"探矿阶梯承重/净空变化，停止挖掘以保留支撑: {detail} fluid_free={column[1]}"
            if stage == "landed":
                raise Replan(message)
            raise MineStepUnsafe(stage, message)

    def can_reach_cut(status: dict, cell: Cell, column: _ColumnSnapshot) -> bool:
        if not (surface or ground_cover):
            return can_reach_block(ex, status, cell, reject_waterlogged=True)
        # Only the observed thin layer under the miner's feet may be treated as clear.
        foot = column[2].get(origin)
        cache = ({origin: {"name": "air"}} if foot and _dry_name(foot) == "snow" and _thin_snow(foot)
                 else None)
        return can_reach_block(ex, status, cell, passable=_CLEAR_WITH_COVER if surface else _CLEAR_WITH_GROUND_COVER,
                               reject_waterlogged=True, cache=cache)

    def recovery_status_ok(status: dict) -> bool:
        return (grounded_at(status, origin) and guarded_status_ok(status)
                and bool(status.get("ready")) and status.get("alive", True) and not state.in_safe_mode)

    def dig_cut(status: dict, cell: Cell, target: list[int], name: str, collect: bool, tool: str | None, *,
                retry: bool = False) -> Generator[dict, None, dict]:
        # Do not let drop pathfinding pull a guarded miner into a half-cut column.
        if before_action is not None:
            before_action(status, cell)
        if gravity_cuts and cell != origin:
            column = _mine_column(ex, pos, force=True)
            check_column(status, column, "重力块开凿前")
            index = 4 - (cell[1] - y)
            # Don't remove the block supporting an upper cut that has filled back in.
            if (column[0][index] != name or column[2][cell].get("diggable") is False
                    or any(upper not in _CLEAR_AIR for upper in column[0][2:index])
                    or not can_reach_cut(status, cell, column)):
                raise MineStepUnsafe("cut", "重力块开凿列未保持从上到下的可达净空")
            if not recovery_status_ok(state.st):
                raise Replan("重力块开凿前站位变化或被抢占")
            if name in STAIR_GRAVITY_BLOCKS:
                card_hit("C-1054", f"在干燥稳固顶板下自上而下切除 {name}")
        try:
            with track_local_mutation(ex, state, target, dimension=str(start.get("dimension") or "overworld")):
                if restricted or retry or dig_resync_stances is not None:
                    return ex.dig(target, collect=collect, tool=tool, stop_on=("hurt", "death"), retries=0)
                return ex.dig(target, collect=collect, tool=tool, stop_on=("hurt", "death"))
        except Replan as exc:
            code, _ = failure(exc)
            # Route callers may recover from this failed action by cutting a different column.
            if code == "dig_unconfirmed" or ((restricted or retry or before_action is not None)
                                             and code in _CUT_REPLAN_CODES):
                yield rec("dig", pos=target, collect=collect, error_code=code)
            raise

    def can_clear_origin_snow(status: dict) -> bool:
        snow = observe_block(ex, origin, force=True)
        if (_dry_name(snow) != "snow" or not cuttable_ground_cover("snow", snow)
                or is_protected_cell(origin) or memo_for(state).is_blocked(origin, dimension=scope[0])):
            return False
        from .mine_return import has_open_mine_ceiling

        return ((surface or (scope[0] == "overworld" and has_open_mine_ceiling(ex, origin)))
                and can_reach_block(ex, status, origin, passable=_CLEAR_WITH_COVER, reject_waterlogged=True)
                and recovery_status_ok(state.st))

    def cut_with_confirmation(
        status: dict, cell: Cell, target: list[int], name: str, collect: bool, tool: str | None,
        picks: frozenset[str], receipt_pick: str,
    ) -> Generator[dict, None, dict]:
        try:
            return (yield from dig_cut(status, cell, target, name, collect, tool))
        except Replan as exc:
            if failure(exc)[0] != "dig_unconfirmed":
                raise
            status = state.refresh_status(ex.client, max_age_s=0)
            if not recovery_status_ok(status):
                raise
            # §4.2: a delayed server update can arrive after the error. Force a
            # per-cell read, bypassing both terrain caches and updating the voxel snapshot.
            block = observe_block(ex, cell, force=True)
            if _dry_name(block) == name and block.get("diggable") is not False:
                time.sleep(0.2)
                status = state.refresh_status(ex.client, max_age_s=0)
                if not recovery_status_ok(status):
                    raise
                block = observe_block(ex, cell, force=True)
                if _dry_name(block) == name and block.get("diggable") is not False:
                    if strict:
                        raise
                    if resync_before_retry:
                        if dig_resync_stances is not None and origin in dig_resync_stances:
                            raise
                        safe_origin, _ = origin_footing(force=True, recovering=not surface)
                        if not safe_origin or not recovery_status_ok(state.st):
                            raise Replan("凿阶未确认，原脚格不适合回中")
                        home = [cx + 0.5, float(cy), cz + 0.5]
                        if dig_resync_stances is not None:
                            dig_resync_stances.add(origin)
                            card_hit("C-606", "探铁阶梯目标仍在，补挖前回原脚格中心")
                        else:
                            card_hit("C-576", "采钻凿阶未确认且目标仍在，先回原脚格中心")
                        yield from recenter_for_dig(ex, home)
                        status = state.refresh_status(ex.client, max_age_s=0)
                        safe_origin, _ = origin_footing(force=True)
                        if (not recovery_status_ok(status) or math.dist(status["pos"], home) > 0.15
                                or not safe_origin or not recovery_status_ok(state.st)):
                            raise Replan("凿阶回中未确认安全落点")
                        if not restricted and can_clear_origin_snow(status):
                            # §4.2: clear only the confirmed thin layer, not its supporting tread.
                            snow_pos = list(origin)
                            card_hit("C-1109", "凿阶回中后清掉可能挡住下挖射线的脚下薄雪")
                            cleared = yield from dig_cut(status, origin, snow_pos, "snow", False, None, retry=True)
                            yield rec("dig", cleared, pos=snow_pos, collect=False)
                            if cleared.get("interrupted_by") or cleared.get("dimension_changed"):
                                raise Replan("清理脚下薄雪中断或切换维度")
                            status = state.refresh_status(ex.client, max_age_s=0)
                            safe_origin, _ = origin_footing(force=True, cleared_feet=True)
                            if not safe_origin or not recovery_status_ok(status) or not recovery_status_ok(state.st):
                                raise Replan("清理脚下薄雪后未确认安全净空")
                            if dig_resync_stances is not None:
                                receipt_pick = yield from prepare_mining_pick(ex, state, allowed=picks)
                                status = state.refresh_status(ex.client, max_age_s=0)
                                if not recovery_status_ok(status):
                                    raise Replan("凿阶补挖前站位或作业状态变化")
                    if before_dig is not None:
                        state.refresh_inventory(ex.client)
                        if (yield from before_dig(cell)) is False:
                            raise MineStepUnsafe("budget", "探矿阶梯补挖余量不足，停止开凿") from exc
                        status = state.refresh_status(ex.client, max_age_s=0)
                        if not recovery_status_ok(status):
                            if resync_before_retry:
                                raise Replan("凿阶回中后站位或作业状态变化")
                            raise
                        _require_mining_pick(ex, state, status, picks, receipt_pick)
                    elif dig_resync_stances is not None:
                        _require_mining_pick(ex, state, status, picks, receipt_pick)
                    column = _mine_column(ex, pos, force=True)
                    check_column(status, column, "补挖前")
                    if not can_reach_cut(status, cell, column):
                        if resync_before_retry:
                            raise Replan("凿阶回中后切削目标不可达，重新观察")
                        raise
                    block = observe_block(ex, cell, force=True)
                    if (_dry_name(block) == name and block.get("diggable") is not False
                            and (not ground_cover or name not in cover_names or cuttable_ground_cover(name, block))
                            and (not guarded or name in cover_names
                                 or block.get("harvest_tool_ok") is not False)
                            and recovery_status_ok(state.st)):
                        card_hit("C-506", "目标仍在且原站位安全，探矿阶梯仅补挖一次")
                        return (yield from dig_cut(status, cell, target, name, collect, tool, retry=True))
            if _dry_name(block) in _CLEAR_AIR and recovery_status_ok(state.st):
                card_hit("C-506", "探矿阶梯复查确认目标已清空，跳过补挖")
                return {"dug": name, "confirmed_by": "get_block"}
            if resync_before_retry:
                raise Replan("凿阶未确认，目标或作业状态已变化，重新观察")
            raise

    def restore_stance(status: dict, column: _ColumnSnapshot, phase: str, message: str,
                       *, cleared: bool = False) -> Generator[dict, None, tuple[dict, _ColumnSnapshot]]:
        nonlocal corrected
        settled = await_ground(status)
        if dry_same_world(settled) and settled is not status:
            column = _mine_column(ex, pos, max_age_s=MINING_PROBE_MAX_AGE_S)
        status = settled
        if grounded_at(status, origin) or grounded_at(status, landing):
            return status, column
        cell = cell_at(status)
        if not dry_same_world(status) or cell is None or status.get("on_ground") is not True:
            raise Replan(f"{message}: {diagnostic(phase, origin, status, column[0])}")
        nx, ny, nz = cell
        # Never recover from the column being cut: the remaining floor may be a dig target.
        if (nx, nz) == (x, z) or abs(nx - cx) + abs(nz - cz) > 1 or abs(ny - cy) > 1:
            raise Replan(f"{message}: {diagnostic(phase, origin, status, column[0])}")
        current_footing = _footing(ex, cell, max_age_s=MINING_PROBE_MAX_AGE_S)
        if not _safe_footing(current_footing, solid):
            raise Replan(f"{message}: {diagnostic(phase, origin, status, current_footing)}")
        if cell == (cx, cy + 1, cz):
            # G-819: the old feet block was restored and is now the confirmed floor.
            detail = diagnostic(phase, origin, status, current_footing)
            raise MineStepUnsafe("stance", f"{message}：旧站位成为承重: {detail}", raised_stance=cell)
        safe_home, home_footing = origin_footing(recovering=not corrected)
        if corrected or not safe_home:
            detail = diagnostic(phase, origin, status, home_footing)
            raise Replan(f"{message}: {detail} corrected={corrected}")
        check_column(status, column, phase, cleared=cleared)

        corrected = True
        home = [cx + 0.5, float(cy), cz + 0.5]
        after = await_ground((yield from _recenter_stance(ex, state, home)))
        if grounded_at(after, landing):
            return after, _mine_column(ex, pos, max_age_s=MINING_PROBE_MAX_AGE_S)
        if grounded_at(after, origin):
            safe_home, home_footing = origin_footing()
            if safe_home:
                return after, _mine_column(ex, pos, max_age_s=MINING_PROBE_MAX_AGE_S)
        raise Replan(f"{message}: {diagnostic(phase + '/回正后', origin, after, home_footing)}")

    def reanchor_entry() -> Generator[dict, None, bool]:
        from .nav import overlaps_player_aabb

        # Do not cross the unsupported cell to reach a tread on the far side.
        adjacent = [(cx + dx, cy, cz + dz) for dx, dz in CARDINALS]
        for dy in (0, -1):
            for nx, _, nz in adjacent:
                edge = (nx, cy, nz)
                if not overlaps_player_aabb(start["pos"], edge):
                    continue
                stand = (nx, cy + dy, nz)
                if not dry_footing(ex, stand, solid, force=True, allow_cover=True, surface=surface):
                    continue
                if dy and mining_name(ex, (nx, cy + 1, nz), force=True, strict=True) not in _CLEAR_AIR:
                    continue  # Swept head space before dropping to the lower tread.
                current = state.refresh_status(ex.client, max_age_s=0, force_network=True)
                if not (recovery_status_ok(current) and state.connection_epoch == cut_connection
                        and overlaps_player_aabb(current["pos"], edge)):
                    raise Replan("探矿起点短移前状态或站位已变化")
                point = [nx + 0.5, float(stand[1]), nz + 0.5]
                try:
                    result = ex.move_to(pos=point, rng=0, timeout=3, retries=0, stop_on=("hurt", "death"))
                except Replan as err:
                    code, extra = failure(err)
                    if (code not in (*NAV_FAIL_CODES, "timeout", "read_timeout")
                            or extra.get("cause") in ("hurt", "death", "stop") or extra.get("dimension_changed")):
                        raise
                    yield rec("move_to", pos=point, reason="stair_entry_reanchor", error_code=code)
                else:
                    yield rec("move_to", result, pos=point, reason="stair_entry_reanchor")
                    if result.get("interrupted_by") or result.get("dimension_changed"):
                        raise Replan("探矿起点短移被打断或切换维度")
                after = await_ground(state.refresh_status(ex.client, max_age_s=0, force_network=True))
                if not guarded_status_ok(after) or state.connection_epoch != cut_connection or state.in_safe_mode:
                    raise Replan("探矿起点短移后状态不安全")
                if grounded_at(after, stand) and dry_footing(
                    ex, stand, solid, force=True, allow_cover=True, surface=surface,
                ):
                    card_hit("C-1282", "探铁搭边起步短移后确认邻格实底，重新选择下一阶")
                    return True
                return False  # One move only; do not chain movement from an unconfirmed stance.
        return False

    if not dry_same_world(start):
        raise Replan(f"探矿阶梯开工状态不安全: {diagnostic('前置', origin, start)}")
    # on_ground can mean the player's collision box rests on a neighboring tread.
    # Keep passable entry cover; only surface cuts admit full snow as floor.
    safe_origin, footing = origin_footing()
    if not safe_origin:
        grounded = start.get("on_ground") is True
        if (allow_entry_reanchor and not strict and footing[0] in _CLEAR_AIR
                and footing[1] in _CLEAR_WITH_COVER and footing[2] in _CLEAR_WITH_COVER
                and recovery_status_ok(start) and (yield from reanchor_entry())):
            raise MineStepUnsafe("stance", "探矿已在邻格重锚，重新选择下一阶",
                                 reason="entry_reanchored", origin=origin)
        card_hit("C-858", "脚格缺少干燥实底或净空，开挖前拒绝起步")
        detail = diagnostic("前置", origin, start, footing)
        raise MineStepUnsafe("stance", f"探矿阶梯起点未确认安全支撑: {detail}",
                             reason="entry_footing" if grounded else None, origin=origin)
    if y != cy - 1 or abs(x - cx) + abs(z - cz) != 1:
        detail = diagnostic("前置", landing, start)
        raise MineStepUnsafe("stance", f"阶梯落点须位于现场站位相邻方向且低一格: {detail}")
    if not centered(start):
        current = state.st
        if not guarded_status_ok(current):
            raise Replan(f"探矿阶梯回中前状态不安全: {diagnostic('前置', origin, current)}")
        if not grounded_at(current, origin):
            raise MineStepUnsafe("stance", f"探矿阶梯回中前未确认站稳: {diagnostic('前置', origin, current)}")
        card_hit("C-858", "起点有实底但偏离中心，先回中再开凿")
        current = yield from _recenter_stance(ex, state, [cx + 0.5, float(cy), cz + 0.5])
        if not guarded_status_ok(current):
            raise Replan(f"探矿阶梯回中后状态不安全: {diagnostic('回中后', origin, current)}")
        if not (grounded_at(current, origin) and centered(current)):
            raise MineStepUnsafe("stance", f"探矿阶梯回中未确认安全站位: {diagnostic('回中后', origin, current)}")
        safe_origin, footing = origin_footing(force=True)
        if not safe_origin:
            detail = diagnostic("回中后", origin, current, footing)
            raise MineStepUnsafe("stance", f"探矿阶梯回中未确认安全支撑: {detail}")
    column = _mine_column(ex, pos, max_age_s=MINING_PROBE_MAX_AGE_S)
    if restricted and any(name not in _CLEAR_AIR for name in column[0][2:]):
        state.refresh_inventory(ex.client)
        for dy, name in zip((2, 1, 0), column[0][2:]):
            _cut_allowed_picks(state, name, (x, y + dy, z), allowed_picks, start)
    check_column(start, column, "前置")
    if "moss_block" in column[0]:
        card_hit("C-921", "苔藓块作为承重、顶板或待挖格通过矿梯开工检查")
    if surface and not _safe_column(column, solid, pos):
        card_hit("C-741", "确认干燥表层雪被或整块雪可用于开凿地表阶梯")

    known_air_set: set[tuple[int, int, int]] = {
        (int(c[0]), int(c[1]), int(c[2])) for c in known_air
    } | {(cx, cy, cz), (cx, cy + 1, cz), (cx, cy + 2, cz)}
    dug = False

    for dy in (2, 1, 0):
        cell = (x, y + dy, z)
        target = list(cell)
        observed = mining_name(ex, cell, strict=True, max_age_s=MINING_PROBE_MAX_AGE_S)
        if observed in _CLEAR_AIR:
            known_air_set.add(cell)
            continue
        phase = "挖后" if dug else "前置"
        picks = allowed_picks
        planned = ""
        if before_dig is not None:
            current = state.refresh_status(ex.client, max_age_s=0)
            if not guarded_status_ok(current):
                raise Replan(f"探矿阶梯耐久检查前状态不安全: {diagnostic(phase, origin, current)}")
            column = _mine_column(ex, pos, force=strict, max_age_s=MINING_PROBE_MAX_AGE_S)
            if strict:
                if not recovery_status_ok(current):
                    raise Replan("覆盖阶梯开凿前已离开安全起步格")
            else:
                current, column = yield from restore_stance(current, column, phase, "探矿阶梯站位变化，停止挖掘")
                if not guarded_status_ok(current):
                    raise Replan(f"探矿阶梯站位调整后状态不安全: {diagnostic(phase, origin, current)}")
                if cell_at(current) == landing:
                    check_column(current, column, phase, cleared=True, stage="landed", expected=landing)
                    return dest, after_step(current) if after_step is not None else None
            check_column(current, column, phase)
            planned = column[0][4 - dy]
            if planned in _CLEAR_AIR:
                known_air_set.add(cell)
                continue
            _cut_allowed_picks(state, planned, cell, allowed_picks, current)
            if column[2][cell].get("diggable") is False:
                raise MineStepUnsafe("cut", "探矿目标不可开凿")
            if not can_reach_cut(current, cell, column):
                raise MineStepUnsafe("cut", "探矿目标不在干燥站位的安全视线内")
            if (yield from before_dig(cell)) is False:
                card_hit("C-237", "保留返程耐久，停止开凿阶梯")
                raise MineStepUnsafe("budget", "探矿阶梯余量不足，停止开凿")
            current = state.refresh_status(ex.client, max_age_s=0)
            if not grounded_at(current, origin) or not guarded_status_ok(current):
                raise Replan(f"探矿耐久检查后站位变化: {diagnostic(phase, origin, current)}")
            state.refresh_inventory(ex.client)
            picks = _cut_allowed_picks(state, planned, cell, allowed_picks, current)
        elif strict:
            current = state.refresh_status(ex.client, max_age_s=0)
            if not recovery_status_ok(current):
                raise Replan("覆盖阶梯开凿前已离开安全起步格")
            column = _mine_column(ex, pos, force=True)
            check_column(current, column, phase)
            planned = column[0][4 - dy]
            if planned in _CLEAR_AIR:
                known_air_set.add(cell)
                continue
            picks = _cut_allowed_picks(state, planned, cell, allowed_picks, current)
        cut_name = planned or observed
        # §4.2 auto tool selection suffices for clearing snow, unless a cut or retry needs held-pick evidence.
        clear_snow_without_pick = (
            cut_name in ("snow", "snow_block") and cut_name in cover_names
            and not restricted and dig_resync_stances is None
            and (collect_ores is None or cut_name not in collect_ores)
        )
        if clear_snow_without_pick:
            tool, receipt_pick = None, ""
            if cut_name == "snow_block":
                card_hit("C-1094", "清除雪块不拾取，跳过预装备镐并由挖掘自动选工具")
            else:
                card_hit("C-876", "薄雪不拾取，跳过预装备镐并由挖掘自动选工具")
        else:
            tool, receipt_pick = yield from _prepare_cut_pick(ex, state, cut_name, picks, guarded=restricted)
            if explicit_pick and tool is None:
                if not receipt_pick:
                    raise MiningToolUnavailable("专用开凿镐未确认")
                tool = receipt_pick
        current = state.refresh_status(ex.client, max_age_s=0)
        if (not clear_snow_without_pick and can_restock
                and not spare_attempted and recovery_status_ok(current)):
            cheap_low = bare(cut_name) in CONSERVATION_BLOCKS and low_conservation_pick_budget(state, picks)
            if cheap_low or _low_pick_budget(state, picks):
                from .ore_ledger import required_picks_for_ore

                required = required_picks_for_ore(cut_name)
                if not required or "stone_pickaxe" in required:
                    spare_attempted = True
                    if cheap_low:
                        yield from restock_conservation_pick(ex, state, reserved_columns=spare_columns())
                    elif (yield from try_craft_spare_stone_pick(
                            ex, state, reserved_columns=spare_columns(), can_carve=True, preemptive=True)):
                        card_hit("C-571", "井下镐总耐久不超过八次，开凿前补成一把石镐")
                    current = state.refresh_status(ex.client, max_age_s=0)
                    current = yield from restore_spare_pick_stance(
                        ex, state, current, origin, scope=scope, connection=cut_connection, epoch=cut_epoch,
                        phase="探矿补镐",
                    )
                    if not recovery_status_ok(current):
                        raise Replan("探矿补镐后站位变化或被抢占")
                    tool, receipt_pick = yield from _prepare_cut_pick(ex, state, cut_name, picks, guarded=restricted)
                    current = state.refresh_status(ex.client, max_age_s=0)
        if not dry_same_world(current):
            raise Replan(f"探矿阶梯站位不安全: {diagnostic(phase, origin, current)}")
        # Recheck the terrain view, not an earlier route snapshot; local edits invalidate it.
        column = _mine_column(ex, pos, force=strict, max_age_s=MINING_PROBE_MAX_AGE_S)
        if not strict and has_mining_view(ex):
            card_hit("C-532", "探矿阶梯开凿前按短窗复核区块段，不为装备或站位检查强刷")
        if restricted:
            if not grounded_at(current, origin) or not guarded_status_ok(current):
                raise Replan(f"探矿阶梯开凿前站位变化: {diagnostic(phase, origin, current)}")
        else:
            current, column = yield from restore_stance(current, column, phase, "探矿阶梯站位变化，停止挖掘")
            if cell_at(current) == landing:
                check_column(current, column, phase, cleared=True, stage="landed", expected=landing)
                return dest, after_step(current) if after_step is not None else None
        check_column(current, column, phase)
        name = column[0][4 - dy]
        if name in _CLEAR_AIR:
            known_air_set.add(cell)
            continue
        if not restricted and (tool is not None or clear_snow_without_pick) and name != cut_name:
            raise MineStepUnsafe("cut", "探矿目标变化，停止挖掘")
        clearing_cover = name in cover_names
        collect = name.endswith("_ore") if collect_ores is None else name in collect_ores
        if restricted:
            collect = False
            if name != planned:
                _cut_allowed_picks(state, name, cell, allowed_picks, current)
                raise MineStepUnsafe("cut", "探矿目标变化，停止挖掘")
            if not can_reach_cut(current, cell, column):
                raise MineStepUnsafe("cut", "探矿目标或视线变化，停止挖掘")
            _require_mining_pick(ex, state, current, picks, receipt_pick)
            block = (ex.client.get_block(cell, max_age_s=0, use_sections=False)
                     if has_mining_view(ex) else column[2][cell])
            if (_dry_name(block) != name or block.get("diggable") is False
                    or (clearing_cover and name == "snow" and not _thin_snow(block))):
                raise MineStepUnsafe("cut", "探矿目标变化或不可开凿")
            if not clearing_cover and block.get("harvest_tool_ok") is False:
                raise MiningToolUnavailable(f"探矿开凿前手持镐无法采掘 {name}")
            if not grounded_at(state.st, origin) or not guarded_status_ok(state.st):
                raise Replan("探矿开凿前被抢占或状态变化")
        elif collect_ores is not None:
            from .ore_ledger import required_picks_for_ore

            required = required_picks_for_ore(name)
            if required and not any(pick in allowed_picks and state.count(pick) for pick in required):
                raise MineStepUnsafe("cut", f"探矿阶梯开凿 {target} 的 {name} 缺所需等级的镐")
            if required and not collect and name.endswith("_ore"):
                card_hit("C-281", f"必切副矿 {name} 关闭挖掘内拾取")
        if clearing_cover and not restricted and (
                column[2][cell].get("diggable") is False or not can_reach_cut(current, cell, column)):
            raise MineStepUnsafe("cut", "探矿地表覆盖物不可开凿或不在安全视线内")
        try:
            result = yield from cut_with_confirmation(current, cell, target, name, collect, tool, picks, receipt_pick)
        except MineStepUnsafe:
            raise
        except Replan as exc:
            code, _ = failure(exc)
            if code not in _CUT_REPLAN_CODES:
                raise
            after_err = state.refresh_status(ex.client, max_age_s=0)
            state.refresh_inventory(ex.client)
            if (recovery_status_ok(after_err) if code == "dig_unconfirmed" else
                    grounded_at(after_err, origin) and (not restricted or guarded_status_ok(after_err))):
                # Keep the server code in the veto so callers can tell a stance-level
                # dig desync (API §4.2) from rock that cannot be cut.
                raise MineStepUnsafe(
                    "cut", f"探矿阶梯开凿 {target} 返回 {code}，改试其他方向", reason=code,
                ) from exc
            raise
        used = bare(result.get("tool"))
        if tool in CONSERVATION_PICKS and used == tool and not (
            result.get("warning") or result.get("interrupted_by") or result.get("dimension_changed")
        ):
            card_hit("C-491", f"阶梯开凿确认使用 {tool}，保留铁级镐耐久")
        yield rec("dig", result, pos=target, collect=collect)
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("探矿阶梯开凿中断或切换维度，停止下行")
        dug = True
        state.refresh_inventory(ex.client)
        # Surface cover is removed, not harvested. A shovel or a missing-drops
        # warning does not invalidate the cut; the envelope still has to clear.
        mismatch = used and (used != tool if tool is not None else restricted and used not in picks)
        if not clearing_cover and (result.get("warning") or mismatch):
            raise MiningToolUnavailable("探矿工具告警或已无所需镐，停止开凿")
        # Refresh the whole edited envelope once so later checks share its evidence.
        column = _mine_column(ex, pos, force=True)
        actual = column[0][4 - dy] or mining_name(ex, cell, strict=True, force=True, snapshot={})
        if actual not in _CLEAR_AIR:
            after_dig_status = state.refresh_status(ex.client, max_age_s=0)
            names = column[0] if dry_same_world(after_dig_status) else ()
            detail = diagnostic("挖后", origin, after_dig_status, names)
            message = f"探矿阶梯开凿 {target} 后方块未清除，停止下行: {detail}"
            if grounded_at(after_dig_status, origin):
                raise MineStepUnsafe("cut", message)
            raise Replan(message)
        if ground_cover and clearing_cover:
            card_hit("C-821", "采钻切阶确认清掉干燥薄雪或低矮地被")
        if guarded:
            card_hit("C-237", "预留返程耐久后确认开凿一格阶梯")
        if _best_allowed_pick(state, allowed_picks) is None:
            if restricted:
                cut_name = bare(name)
                reserve = int((state.get_sealed_shelter() or {}).get("exit_pick_uses") or 0)
                if (cut_name in CONSERVATION_BLOCKS and not cut_name.endswith("_ore")
                        and _conservation_pick_left(state, reserve)):
                    card_hit("C-1498", f"开凿 {cut_name} 后主力镐耗尽，石/铜镐仍够出口 {reserve} 耐久")
                    raise MineStepUnsafe("budget", "预留返程的镐已耗尽，普通岩层交回上层改用石镐")
                raise MiningToolUnavailable("预留返程的工具在开凿后未确认")
            from .mine_return import is_underground_in_mine

            if (used not in _STONE_SPARE_REPLACEABLE or not can_restock
                    or not recovery_status_ok(state.refresh_status(ex.client, max_age_s=0))):
                raise MiningToolUnavailable("探矿工具告警或已无所需镐，停止开凿")
            underground = is_underground_in_mine(ex, state)
            if ((not underground and used != "stone_pickaxe") or not (yield from try_craft_spare_stone_pick(
                    ex, state, reserved_columns=spare_columns(), can_carve=underground))):
                raise MiningToolUnavailable("探矿工具告警或已无所需镐，停止开凿")
            if underground:
                card_hit("C-571", f"井下 {used} 耗尽，补成石镐继续探矿")
            yield from prepare_mining_pick(ex, state, allowed=_STONE_PICK_ONLY)
        if plug_caves and not restricted:
            from .mine_shaft import plug_cave_breach
            if (yield from plug_cave_breach(ex, state, target, known_air=known_air_set, player_cell=(cx, cy, cz))):
                raise MineStepUnsafe(
                    "cut", "下挖打穿自然矿道已立即封堵，换向避开",
                    reason="cave_breach", origin=origin, plugged_cell=(x, y + dy, z),
                )
        known_air_set.add((x, y + dy, z))
        if after_dig is not None:
            observation = yield from after_dig()
            if observation is not None:
                return None, observation

    current = state.refresh_status(ex.client, max_age_s=0)
    if not dry_same_world(current) or (guarded and not guarded_status_ok(current)):
        raise Replan(f"探矿阶梯站位变化，停止下行: {diagnostic('下阶前', origin, current)}")
    column = _mine_column(ex, pos, force=strict or gravity_cuts, max_age_s=MINING_PROBE_MAX_AGE_S)
    if strict:
        if not recovery_status_ok(current):
            raise Replan("覆盖阶梯只从已核验起步格下行")
    else:
        current, column = yield from restore_stance(
            current, column, "下阶前", "探矿阶梯站位变化，停止下行", cleared=True,
        )
    if guarded and not guarded_status_ok(current):
        raise Replan(f"探矿阶梯站位调整后状态不安全: {diagnostic('下阶前', origin, current)}")
    if cell_at(current) == landing:
        check_column(current, column, "下阶前", cleared=True, stage="landed", expected=landing)
        return dest, after_step(current) if after_step is not None else None
    check_column(current, column, "下阶前", cleared=True, stage="move")

    from .nav import NavRouteBlocked, is_hop_cluster_blocked, move_segmented

    epoch, hp, hurt_at = ex._preempt_epoch, current.get("health", 20), state.last_hurt_at

    def landing_hazard(status: dict) -> str | None:
        if ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent":
            return "preempted"
        if (not dry_same_world(status) or status.get("on_fire")
                or status.get("ready") is not True or status.get("alive") is not True):
            return "unsafe_status"
        if state.last_hurt_at > hurt_at or status.get("health", 20) < hp:
            return "hurt"
        return None

    if before_action is not None:
        before_action(current, None)
    move_error = None
    with state.checked_mine_landing(None if surface else landing):
        if strict:
            try:
                result = ex.move_to(pos=dest, rng=0.35, timeout=4.0, retries=0, stop_on=("hurt", "death"))
            except Replan as err:
                yield rec("move_to", pos=dest, reason="covered_mining_stair", error_code=failure(err)[0])
                raise
            yield rec("move_to", result, pos=dest, reason="covered_mining_stair")
            if result.get("interrupted_by") or result.get("dimension_changed"):
                raise Replan("覆盖阶梯下行中断或切换维度")
            current = state.refresh_status(ex.client, max_age_s=0)
        else:
            try:
                # The column and its faces are checked. A wet landing must stop, not auto-route to shore.
                current = yield from move_segmented(ex, state, dest, rng=1, avoid_water=False)
            except NavRouteBlocked as err:
                move_error = err
                current = state.refresh_status(ex.client, max_age_s=0)
        began = monotonic()
        deadline = began + 0.8
        airborne = current.get("on_ground") is False
        # Only the feet band [y, y+1) of the verified column gets the longer wait.
        # At y+1 the old one-shot recenter is still the recovery path.
        in_band_on_receipt = cell_at(current) == landing

        def stop_fast(status: dict) -> bool:
            return (landing_hazard(status) is not None
                    or (in_band_on_receipt and cell_at(status) != landing))

        current = await_ground(current, started_at=began, stop=stop_fast)
        wait_reason = landing_hazard(current)
        if wait_reason is None and airborne and in_band_on_receipt and monotonic() > deadline:
            wait_reason = "deadline"
        tail_polled = False
        while (wait_reason is None and in_band_on_receipt and cell_at(current) == landing
               and current.get("on_ground") is False):
            remaining = deadline - monotonic()
            if remaining < 0.08:
                wait_reason = "deadline"
                break
            time.sleep(min(0.1, remaining))
            if (wait_reason := landing_hazard(state.st)) is not None:
                break
            if monotonic() > deadline:
                wait_reason = "deadline"
                break
            if not tail_polled:
                card_hit("C-275", "短窗后在已核验目标脚格内继续确认落地")
                tail_polled = True
            current = state.refresh_status(ex.client, max_age_s=0)
            wait_reason = landing_hazard(current)
            if wait_reason is None and monotonic() > deadline:
                wait_reason = "deadline"

    wait_ms = round((monotonic() - began) * 1000)
    landing_delay_ms = wait_ms
    message = "探矿阶梯未确认到达落脚点，停止下行"
    # Expiring the passive wait can trigger one correction, not confirm a landing.
    same_cell_airborne = (not corrected and wait_reason in (None, "deadline")
                          and current.get("on_ground") is False and cell_at(current) == landing)
    if wait_reason is None or same_cell_airborne:
        column = _mine_column(ex, pos, force=strict, max_age_s=MINING_PROBE_MAX_AGE_S)
        if not strict and has_mining_view(ex):
            card_hit("C-532", "探矿阶梯落地复核复用未编辑的短窗区块段")
        check_column(current, column, "下阶后", cleared=True, stage="landed", expected=landing)
        latest = state.st
        hazard = landing_hazard(latest)
        wait_reason = hazard or wait_reason
        recenter_here = (same_cell_airborne and hazard is None
                         and cell_at(latest) == landing and latest.get("on_ground") is False)
        if not strict and (recenter_here or (wait_reason is None and not corrected
                                           and cell_at(current) == cell_at(latest) == above_landing)):
            if recenter_here:
                card_hit("C-290", "安全目标脚格仍未落地，执行一次同格居中")
            current = await_ground(
                (yield from _recenter_stance(ex, state, dest, landing=True)),
                stop=lambda status: (landing_hazard(status) is not None
                                     or (recenter_here and cell_at(status) != landing)),
            )
            wait_reason = landing_hazard(current)
            landing_delay_ms = round((monotonic() - began) * 1000)
            if wait_reason is None:
                column = _mine_column(ex, pos, max_age_s=MINING_PROBE_MAX_AGE_S)
                check_column(current, column, "下阶回正后", cleared=True, stage="landed", expected=landing)
                wait_reason = landing_hazard(state.st)
    if wait_reason == "preempted":
        card_hit("C-1007", "下阶落地确认遇安全抢占，交还安全调度而不报落点失败")
        if after_step is not None and grounded_at(current, landing):
            after_step(current)
        raise Replan("interrupted: 探矿阶梯落地期间被安全调度抢占") from ApiError("interrupted")
    if wait_reason == "hurt":
        card_hit("C-1357", "下阶落地期间受击，交还受击调度而不报落点失败")
        if after_step is not None and grounded_at(current, landing) and grounded_at(state.st, landing):
            after_step(current)
        raise Replan("interrupted: 探矿阶梯落地期间受击") from ApiError("interrupted", extra={
            "cause": "hurt", "pos": current.get("pos"), "health": current.get("health"),
            "nearest_hostile": current.get("nearest_hostile"),
        })
    if wait_reason is None and grounded_at(current, landing) and not grounded_at(state.st, landing):
        wait_reason = "landing_changed"
    if wait_reason is not None or not grounded_at(current, landing):
        at_safe_origin = wait_reason is None and grounded_at(current, origin) and grounded_at(state.st, origin)
        cell = cell_at(current)
        if wait_reason is None:
            if cell is None or (cell[0], cell[2]) != (x, z):
                wait_reason = "left_column"
            elif cell[1] < y:
                wait_reason = "below_target"
            elif cell[1] > y:
                wait_reason = "above_target"
            else:
                wait_reason = "not_grounded"
        detail = diagnostic("下阶后", landing, current, column[0])
        suffix = f"; {move_error}" if move_error else ""
        detail = f"{detail} wait_reason={wait_reason} wait_ms={wait_ms}{suffix}"
        if (at_safe_origin and move_error is not None
                and is_hop_cluster_blocked(state, landing, dimension=scope[0])):
            card_hit("C-235", "下阶落脚簇冷却且仍在干燥起点，向探矿选点层透传")
            raise MineStepRouteCooling(f"{message}: {detail}") from move_error
        raise Replan(f"{message}: {detail}") from move_error
    if airborne:
        ex.log(f"[stair_landing_wait] expected={landing} wait_reason=landed landing_delay_ms={landing_delay_ms}")
    return dest, after_step(current) if after_step is not None else None


def _same_world(start: dict, current: dict) -> bool:
    return (current.get("alive") is not False and current.get("ready") is not False
            and start.get("dimension") == current.get("dimension")
            and start.get("server") == current.get("server")
            and start.get("last_death") == current.get("last_death"))


def _candidate_pos3(entry: Any) -> tuple[float, float, float]:
    raw = entry["pos"] if isinstance(entry, Mapping) else entry
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def sort_ore_candidates(origin: Sequence[float], candidates: Sequence[Any], *, max_dy: int = 8) -> list:
    """按竖直高差分层排序矿点候选：`|dy| <= max_dy` 优先，再按 `(|dy|, 欧氏距离)` 升序。"""
    origin_3d = (float(origin[0]), float(origin[1]), float(origin[2]))

    def _key(entry: Any) -> tuple[int, float, float]:
        pos_3d = _candidate_pos3(entry)
        abs_dy = abs(pos_3d[1] - origin_3d[1])
        tier = 0 if abs_dy <= max_dy else 1
        return (tier, abs_dy, math.dist(origin_3d, pos_3d))

    return sorted(candidates, key=_key)


def reach_ore(
    ex: Executor,
    state: State,
    target_pos: Sequence[int],
    *,
    skill_name: str = "mining",
    reach: float = DIG_EYE_REACH,
    move_rng: int = 3,
    move_timeout: float = 30.0,
    max_clear: int = 2,
    protected_fn=None,
) -> Generator[dict, None, list[int]]:
    """委托 `reach_and_act` 在 `reach` 眼距内抵近矿点并清理视线遮挡（保持干脚）。"""
    from .reach import reach_and_act

    return (yield from reach_and_act(
        ex,
        state,
        target_pos,
        skill_name=skill_name,
        reach=reach,
        move_rng=move_rng,
        move_timeout=move_timeout,
        max_clear=max_clear,
        protected_fn=protected_fn,
        settle_dry=True,
    ))
