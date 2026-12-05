"""Diamond collection and equipment entry points for the T1 harness."""
from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import closing
from dataclasses import dataclass
from itertools import chain
import math
from time import monotonic, sleep
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan, State, has_equipped_armor, is_mine_night_window
from .base import Param, Skill, failure, rec
from .camp_plan import _PLAIN_STACK_FIELDS, armor_equip_slot_for, empty_slot_count, full_without_pickup_stack
from .deep_dark import observe_mine_sculk
from .declutter import DropUnconfirmed, drop_junk_in_place, pickup_backoff_remaining, select_junk
from .diamond_branch import (
    DEEP_DIAMOND_MIN_CUTS, DEEP_DIAMOND_RIB_LENGTH, DEEP_DIAMOND_RIB_SPACING, DEEP_DIAMOND_Y,
    DIAMOND_RIB_SPACING, SHAFT_TREAD_JOIN_RADIUS, mark_deep_diamond_rib, nearby_shaft_tread,
    primary_diamond_spine, spine_rejoin, walk_spine_rejoin,
)
from .diamond_camp import (
    CAMP_MAX_Y, camp_cell, camp_kit_block, camp_kit_waived, camp_pick_repair_ready, camp_route,
    camp_tunnel_layer, camp_tunnel_round, diamond_camp, ensure_diamond_camp, only_stone_picks,
    restore_camp_shaft, route_ready,
)
from .diamond_radar import GUIDANCE_RADIUS, OreRadar
from .diamond_site import (
    CARDINALS, CONTAINERS, DIAMOND_ORES, Cell, DiamondStanceBlocked, DiamondStanceUnconfirmed,
    _above, _approach,
    _DescentRejection, _dry_name, _in_reach, _nearby, _observe_excavation, _patch_descent_faces,
    _grounded_dry_status, _safe_excavation, _safe_status, _settled_status, _stance_hazard,
    _standing, _standing_with, approach_below_tread, cave_tread, ensure_stable_diamond_stance,
)
from .diamond_trip import (
    DIAMOND_SHAFT_RESUME_Y, DIAMOND_SHAFT_RETURN_RADIUS, DiamondTrip, consume_diamond_resume,
    diamond_resume, diamond_trip_cell,
)
from .diamond_wall import WallResult, cave_face, mine_wall_ore, wall_plan, wall_within_steps
from .field import (
    DropNotCollected, LocalMoveMiss, _slot_item, equip_item, mine_block_batch, move_local, scan_blocks,
)
from .food_forage import collect_visible_drops, forage_move
from .gravel import GravelSweep
from .landmark_nav import SURFACE_LAVA_MIN_Y
from .iron_lava import mine_lava_sources, try_fill_mine_lava
from .items import (
    AIR, NAV_FAIL_CODES, PICKAXE_ORDER, PLACEABLE_BLOCKS, STONE_OR_BETTER_PICKS, bare,
    stack_remaining_durability,
)
from .mine_return import (
    _dry_reentry_cells, _natural_mine_roof, _stair_edge, continuing_dry_descent, has_open_mine_ceiling,
    is_in_known_mine, observed_missing_mine_roof, record_mine_trail, recorded_mine_waypoints,
    recorded_workings, redirect_directions, resume_iron_mine_trail,
)
from .mine_shaft import (
    DEEP_SHAFT_MAX_Y, DEEP_SHAFT_MIN_DROP, DESCENT_SIDE_ORES, DIAMOND_LAYER_Y, _same_descent_context,
    HERRINGBONE_RIB_LENGTH,
    BranchProgress,
    branch_mine_level, column_has_water, column_touches_natural_cave, cool_shaft_entry,
    find_natural_cave_breach_cells, horizontal_step, navigate_to_shaft, plug_descent_fluids,
    plug_or_detour_water, remember_shaft_descent,
    safe_horizontal_cell, saved_shaft_route, shaft_entry_cooling, shaft_entry_recently_blocked, shaft_waypoints,
    sweep_descent_side_ores,
)
from .mine_water import prepare_mine_water
from .mine_shelter import (
    KIND as MINE_SHELTER, can_seal_mine, mine_enclosed_branch, mine_shelter_at_stance,
    mine_work_ready, mine_work_scope, seal_mine,
)
from .mining import (
    CONSERVATION_BLOCKS, CONSERVATION_PICKS, SOLID_SUPPORT, STAIR_GRAVITY_BLOCKS,
    MineStepUnsafe, MiningToolUnavailable,
    cuttable_ground_cover, dry_footing, low_conservation_pick_budget, mine_step, restock_conservation_pick,
    safe_mine_column, select_conservation_pick,
    try_craft_spare_iron_pick,
)
from .mining_terrain import mining_block, mining_blocks, section_mining_blocks
from .nether_mining import try_cast_mine_obsidian
from .nav import NavRouteBlocked
from .night_shelter import (
    DEEP_MINE_WORK_MAX_Y, DEEP_MINE_WORK_MIN_FOOD, DEEP_MINE_WORK_MIN_HP, NightShelter, deep_sealed_mine,
    is_night_shelter_window, night_work_safety, safe_for_night_work, shelter_at_stance, should_open_shelter,
)
from .observations import observe_block, refresh_inventory as _fresh_inventory
from .ore_ledger import (
    OVERWORLD_ALL_ORES, REDSTONE_STOCK_TARGET, _walk_edge, ore_category,
    query_harvestable_memo_ores, record_ore_observations, required_picks_for_ore, walk_dry_ore_route,
)
from .pick_budget import DEEP_DESCENT_TARGET_Y, IRON_PICK_INGOTS, iron_pick_entries
from .recipes import RECIPES, craft_recipe
from .registry import register
from .shelter_descent import COVERED_MINING_STAIR, CoveredMining, deep_covered_mine_entry
from .shelter_work import (
    _mining_site, _seal_cells, mark_shelter_craft_path_blocked, require_shelter_worksite,
    shelter_mining_safety_pause, shelter_seals_intact,
)
from .sightline import DIG_EYE_REACH, eye_to_block_dist, feet_pos
from .sightline import block_cell as _cell
from .sightline import foot_center as _center
from .stronghold import STRONGHOLD_SCAN_BLOCKS
from .voxel_cache import VoxelCache
from .windows import is_storage_window, take_container_item, window_amount, window_view
from .workstations import temp_station

DIAMOND_ARMOR_ORDER = ("diamond_boots", "diamond_chestplate", "diamond_leggings", "diamond_helmet")
_DIAMOND_PICKS = ("diamond_pickaxe", "netherite_pickaxe")
_IRON_PICKS = tuple(pick for pick in PICKAXE_ORDER if pick in (*_DIAMOND_PICKS, "iron_pickaxe"))
_FULL_PICK_USES = {"iron_pickaxe": 250, "diamond_pickaxe": 1561, "netherite_pickaxe": 2031}
_MAX_TERRAIN_CUT_USES = 4
_PROSPECT_PICK_USES = 16
_ORE_PICK_RESERVE = 3
_DEEP_LOCAL_ORE_Y = -40
_CLEAR_FAIL_CODES = frozenset({
    *NAV_FAIL_CODES, "out_of_reach", "dig_unconfirmed", "protected_region",
    "not_loaded", "cannot_interact", "no_los", "los_blocked", "cannot_clear",
    "timeout", "replan",
})
_ORE_APPROACH_CACHE = "mine_diamond_approach"
_ORE_APPROACH_MOVE_CODES = frozenset((*NAV_FAIL_CODES, "timeout"))
_MAX_ORES = 24
_MAX_EXTRA_DIAMOND_ORES = 8
_DIAMOND_DIG_SKIPS = frozenset(("dig_unconfirmed", "out_of_reach", "protected_region"))
_EXTRA_DIG_SKIPS = _DIAMOND_DIG_SKIPS | {"nothing_to_dig", "undiggable", "inventory_full", "not_loaded"}
_MIN_Y = DIAMOND_LAYER_Y
_DEEP_BRANCH_Y = -48
_PARTIAL_BRANCH_Y = -16
_MAX_BRANCH_GROUPS = 3
_MAX_HOLLOW_DETOURS = 4
_HOLLOW_STRAIGHT_LIMIT = 4
_DETOUR_ROCK = SOLID_SUPPORT - DIAMOND_ORES
_RECOVERY_PICKS = frozenset(CONSERVATION_PICKS)
_RECOVERY_ROCK = _DETOUR_ROCK & CONSERVATION_BLOCKS
_PROSPECT_BUDGET_S = 420.0  # Initial and deep-branch inactivity budget.
_DEEP_EXTENSION_S = 150.0
DIAMOND_MAX_ATTEMPT_S = _PROSPECT_BUDGET_S + _DEEP_EXTENSION_S
_SCAN_RADIUS = 32
_ORE_GUIDANCE_REACH = 30
_LEVEL_ORE_REACH = 30
_LEVEL_ORE_MAX_DY = 4
_ORE_STEP_LIMIT = 6
_ORE_REVISIT_LIMIT = 2
_CAVE_APPROACH_DISTANCE = 9.0
_LOCAL_WALL_RADIUS = 3
_RADAR_WALL_STEPS = 16
_NIGHT_ORE_REACH = 8
_NIGHT_DEFER_ORE_REACH = 6.0
_KNOWN_DIAMOND = "diamond_ore_known"
_DIAMOND_WEAR_TAG = "pick_uses:"
_CUT_SCAN_RADIUS = 5
_DIAMOND_MAX_GEN_Y = 16  # Vanilla Overworld, Minecraft 1.21.
# A stair drifts about one column per two levels, so a 120 级 shaft can end ~60 格 off its
# start column. The radar only reaches 64 格 (3D), which never covers a remembered ore deep
# below the surface; a fresh shaft there still needs a bearing.
_DIAMOND_BEARING_REACH = 96.0
_DIAMOND_BEARING_MIN_DROP = 16
_UPPER_FISHBONE_MIN_STAIRS = 25
_NON_SHAFT_VETOES = ("roof", "visited", "cut_fluid", "face_fluid")
_DESCENT_OBSERVATION_MAX_AGE_S = 1.0
_DESCENT_DIRECTIONS = dict(zip(CARDINALS, ("east", "south", "west", "north")))
_MAX_STAIR_PATCH = 6
_MAX_DESCENT_FLUID_PLUGS = 6

_SHAFT_APPROACH_RADIUS = 64.0

LAPIS_ORES = frozenset(("lapis_ore", "deepslate_lapis_ore"))
REDSTONE_ORES = frozenset(("redstone_ore", "deepslate_redstone_ore"))
_REDSTONE_MAX_Y = 15
_REDSTONE_TARGET = REDSTONE_STOCK_TARGET
_REDSTONE_QUOTA_BLOCKS = 4
_DESCENT_NON_REDSTONE_ORES = DESCENT_SIDE_ORES - REDSTONE_ORES
BONUS_ORES = LAPIS_ORES | REDSTONE_ORES
_BONUS_ORE_INFO = {
    "lapis_ore": ("lapis_ore", LAPIS_ORES, "lapis_lazuli"),
    "deepslate_lapis_ore": ("lapis_ore", LAPIS_ORES, "lapis_lazuli"),
    "redstone_ore": ("redstone_ore", REDSTONE_ORES, "redstone"),
    "deepslate_redstone_ore": ("redstone_ore", REDSTONE_ORES, "redstone"),
}


def _record_descent_diamonds(memo, blocks):
    if memo is None:
        return
    for block in blocks:
        if block["name"] in DIAMOND_ORES:
            memo.record_seen("diamond_ore", block["name"], block["pos"],
                             dimension="overworld", dist=block.get("dist"))
            card_hit("C-1619", "下梯扫到暴露钻石，先记台账再尝试顺采")


_BONUS_STABLE = SOLID_SUPPORT | frozenset(PLACEABLE_BLOCKS) | DIAMOND_ORES | BONUS_ORES | {"bedrock", "obsidian"}
_FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


@dataclass(frozen=True, slots=True)
class _DescentObservation:
    origin: Cell
    landing: Cell
    n_actions: int
    preempt_epoch: int
    scope: tuple[str, int, int]
    checked_at: float
    blocks: dict[Cell, dict]


def _voxel_cache(state):
    try:
        from . import voxel_cache
        return voxel_cache.voxel_cache_for(state)
    except ImportError:
        return None


def _world_memo(state):
    try:
        from .world_memo import memo_for
        return memo_for(state)
    except ImportError:
        return None


def _reach_mod():
    try:
        from . import reach
        return reach
    except ImportError:
        return None


def _bounded_move_to(ex, pos, *, rng=1, timeout=30.0):
    try:
        return ex.move_to(pos=pos, rng=rng, timeout=timeout, retries=0)
    except TypeError:
        return ex.move_to(pos=pos, rng=rng)


def _safe_side_cut(ex, origin, ore, protected, *, materials) -> bool:
    """Verify stance support, dry neighbors and a stable roof before cutting a side face."""
    preserved = {_above(cell, dy) for cell in {origin, *protected} for dy in (-1, 0, 1)}
    if ore in preserved:
        return False
    x, y, z = ore
    stances = (origin, *protected[-2:])
    faces = [(x + dx, y + dy, z + dz) for dx, dy, dz in _FACES]
    snapshot = section_mining_blocks(
        ex, (ore, *faces, *(_above(cell, dy) for cell in stances for dy in (-1, 0, 1))),
    )

    def read(cell):
        return mining_block(ex, cell, snapshot=snapshot)

    if not all(_standing_with(read, cell) for cell in stances):
        return False
    if _dry_name(read(_above(ore, 1))) not in _BONUS_STABLE | AIR:
        return False
    if not all(_dry_name(read(cell)) for cell in faces):
        return False
    block = read(ore)
    return _dry_name(block) in materials and block.get("diggable") is not False


def _oreward_distance(origin, ore, direction):
    dx, dz = direction
    return (origin[0] + dx - ore[0]) ** 2 + (origin[2] + dz - ore[2]) ** 2


def _ore_wear_needed(origin: Cell, ore: Cell) -> int:
    x, y, z = origin
    ox, oy, oz = ore
    return 2 * (abs(x - ox) + abs(z - oz) + max(0, y - oy)) + 2


def _memo_descent_heading(memo, origin: Cell):
    """Aim a fresh shaft at the column of a remembered ore instead of a fixed direction.

    `/status` 站位与记忆里的钻矿常常相距上百格竖直、几十格水平；雷达只覆盖 64 格 3D，
    地表起井时看不到深部已见钻矿。阶梯每下 ~2 格横移 ~1 格，所以井的方向本身决定了
    终点列。只在浅层起井（Y>16）且存在明显更深的已见矿时才起作用。
    """
    if memo is None or origin[1] <= _DIAMOND_MAX_GEN_Y:
        return None, None
    best = None
    for category in ("diamond_ore", _KNOWN_DIAMOND):
        for entry in memo.query(category, dimension="overworld", origin=origin):
            ore = entry.pos
            if entry.block not in DIAMOND_ORES or ore[1] > origin[1] - _DIAMOND_BEARING_MIN_DROP:
                continue
            dx, dz = ore[0] - origin[0], ore[2] - origin[2]
            lateral = math.hypot(dx, dz)
            if not (dx or dz) or lateral > _DIAMOND_BEARING_REACH:
                continue
            if memo.is_blocked(ore, dimension="overworld", category="diamond_ore"):
                continue
            if best is None or lateral < best[0]:
                best = (lateral, dx, dz, ore)
    if best is None:
        return None, None
    lateral, dx, dz, ore = best
    heading = ((1 if dx > 0 else -1), 0) if abs(dx) >= abs(dz) else (0, (1 if dz > 0 else -1))
    return heading, (lateral, ore)


def _known_diamond_approach(state, memo, status, shaft_route, *, target=None):
    """Return a nearby ore or an old shaft to approach it without digging."""
    targets = (target,) if target is not None else [
        entry.pos for entry in memo.query(_KNOWN_DIAMOND, dimension="overworld", origin=status["pos"])
        if not memo.is_blocked(entry.pos, dimension="overworld", category="diamond_ore")
    ]
    if not targets:
        return None, None
    for target in targets:
        if eye_to_block_dist(status, target) <= _NIGHT_DEFER_ORE_REACH:
            return target, None
    best = None
    origin = _cell(status["pos"])
    routes = ((trail[0], trail[-1]) for trail in recorded_mine_waypoints(state))
    if shaft_route:
        routes = chain(routes, ((shaft_route[0], shaft_route[-1]),))
    for start, end in routes:
        entry, tail = _cell(start), _cell(end)
        entry_dist = math.dist(origin, entry)
        if entry_dist > 64.0 or shaft_entry_cooling(state, entry, dimension="overworld"):
            continue
        for target in targets:
            gap = math.dist(tail, target)
            if gap <= _ORE_GUIDANCE_REACH and math.dist(origin, target) > gap:
                candidate = (gap, entry_dist, entry, tail)
                if best is None or candidate < best:
                    best = candidate
    return None, best[2:] if best is not None else None


def _world_block(st) -> str:
    if not st.get("ready") or not st.get("alive") or not bare(st.get("dimension")):
        return "尚无当前维度及可行动状态，无法观察钻石线地形或窗口"
    return ""


def _durable(entry, minimum: int) -> bool:
    durability = (entry or {}).get("durability")
    return (isinstance(durability, (list, tuple)) and len(durability) == 2
            and type(durability[0]) is int and durability[0] >= minimum)


def _has_silk(entry) -> bool:
    return any(
        isinstance(ench, dict) and bare(ench.get("name")) == "silk_touch"
        and type(ench.get("level")) is int and ench["level"] > 0
        for ench in ((entry or {}).get("enchantments") or ())
    )


def _pick(inventory, names, minimum: int) -> str | None:
    held = inventory.get("held") or {}
    entries = (held, *(inventory.get("items") or ()))
    held_name = bare(held.get("name"))
    if held_name in names and _durable(held, minimum) and not _has_silk(held):
        return held_name
    non_silk = next((name for name in names if any(
        bare(entry.get("name")) == name and _durable(entry, minimum) and not _has_silk(entry)
        for entry in entries
    )), None)
    if non_silk is not None:
        return non_silk
    if held_name in names and _durable(held, minimum):
        return held_name
    return next((name for name in names if any(
        bare(entry.get("name")) == name and _durable(entry, minimum) for entry in entries
    )), None)


def _ore_faces(cell):
    x, y, z = cell
    return ((x + dx, y + dy, z + dz) for dx, dy, dz in _FACES)


def _ore_stack_room(inventory, item):
    return sum(64 - entry["count"] for entry in inventory.get("items") or ()
               if bare(entry.get("name")) == item and entry.keys() <= _PLAIN_STACK_FIELDS
               and type(entry.get("count")) is int and 0 < entry["count"] < 64)


def _ensure_ore_space(ex, state, item, *, optional=False, relocate_on_pickup=False, shaft_local=False,
                      protected=(), shaft=None):
    """Aim for two free slots; after both cleanup attempts one suffices for the drop."""
    slots = empty_slot_count(state)
    if slots is None or slots >= 2 or (not shaft_local and _ore_stack_room(state.inventory, item)):
        return True
    card_hit("C-792", f"采集 {item} 前空格不足且无可合并堆叠，走白名单清包")
    stop_on = ("hurt", "death") if shaft_local else None
    try:
        yield from drop_junk_in_place(ex, state, target_slots=2, shaft_seal=shaft_local, stop_on=stop_on)
    except DropUnconfirmed:
        if not shaft_local:
            raise
    if (empty_slot_count(state) or 0) >= 2 or (not shaft_local and _ore_stack_room(state.inventory, item)):
        return True
    if shaft_local:
        from .camp_base import stash_in_diamond_shaft

        tread = diamond_trip_cell(state)
        if tread is not None:
            reserved = {_above(cell, dy) for cell in protected for dy in (-1, 0, 1, 2)}
            yield from stash_in_diamond_shaft(ex, state, protected=reserved, shaft=shaft or tread)
        if (empty_slot_count(state) or 0) >= 2:
            return True
    try:
        yield from drop_junk_in_place(
            ex, state, target_slots=2, aggressive=True, relocate_on_pickup=relocate_on_pickup and not shaft_local,
            shaft_seal=shaft_local, stop_on=stop_on,
        )
    except DropUnconfirmed:
        if not shaft_local:
            raise
    slots = empty_slot_count(state)
    if (slots or 0) >= 2 or _ore_stack_room(state.inventory, item):
        card_hit("C-837", f"常规清包不足，紧急减负后允许采集 {item}")
        return True
    if slots == 1:
        card_hit("C-832", f"清包后仅余一格，继续采集 {item}")
        return True
    if optional:
        return False
    if slots == 0:
        remaining = pickup_backoff_remaining(state)
        if shaft_local or remaining > 0 or not select_junk(state, aggressive=True):
            reason = f"回吸冷却剩余 {remaining:g} 秒" if remaining > 0 else "无合法可丢物，等待背包变化"
            card_hit("C-1038", f"两轮清包后仍无处拾取 {item}，挂起采集：{reason}")
            raise EnvBlocked(
                ("井下背包已满，原地清包/存箱未腾出空间" if shaft_local else
                 "背包已满且当前站位暂无法清包，请先换位/返表存仓或等待回吸冷却结束"),
                missing_predicate="inventory:space", searched_volume="当前站位与已同步背包",
                wake_on="cooldown" if remaining > 0 else "inventory_changed", retry_after_s=remaining,
            )
    raise Replan("背包已满，先腾格再挖钻")


def _can_spare_diamond_tool(inventory) -> bool:
    held = inventory.get("held") or {}
    if bare(held.get("name")) not in _IRON_PICKS or not _durable(held, 2) or _has_silk(held):
        return False
    # §4.2: Executor's default auto tool can choose a faster harvestable pick.
    return not any(bare(entry.get("name")) in _IRON_PICKS
                   and (not _durable(entry, 2) or _has_silk(entry))
                   for entry in inventory.get("items") or ())


def _hand_pick(ex, state, minimum: int):
    inv = _fresh_inventory(ex, state)
    pick = _pick(inv, _IRON_PICKS, minimum)
    if pick is None:
        raise Replan(f"采钻需要铁镐或更高档镐，至少确认 {minimum} 点剩余耐久，请补备镐")
    yield from equip_item(ex, state, pick, min_durability=minimum)
    return pick


def _terrain_pick_stock(state, *, names=_IRON_PICKS, assume_full=False) -> tuple[frozenset[str], int]:
    picks = set()
    total = 0
    for name, count, left in iron_pick_entries(state, include_offhand=False):
        if name not in names:
            continue
        if left is None and assume_full:
            left = _FULL_PICK_USES[name]
        if left is not None:
            picks.add(name)
            total += count * left
    return frozenset(picks), total


def _exit_pick_stock(state) -> int:
    """Confirmed uses on main-inventory picks; held mirrors a slot, offhand is not dig stock."""
    inv = state.inventory
    offhand_slot = (inv.get("offhand") or {}).get("slot")
    total = 0
    for row in inv.get("items") or ():
        if (not isinstance(row, Mapping) or bare(row.get("name")) not in STONE_OR_BETTER_PICKS
                or (offhand_slot is not None and row.get("slot") == offhand_slot)
                or "durability" not in row):
            continue
        count = row.get("count")
        left = stack_remaining_durability(row)
        if type(count) is int and count > 0 and left is not None and left > 0:
            total += count * left
    return total


def _terrain_picks(ex, state, names, *, path, cuts=(), water_detour=False, exit_reserve=None):
    """Check worst-case wear for this cut and restock without leaving the shaft."""
    remaining = _MAX_TERRAIN_CUT_USES if water_detour else sum(name not in AIR for name in names)
    if not remaining:
        return frozenset(_IRON_PICKS)
    _fresh_inventory(ex, state)
    picks, wear = _terrain_pick_stock(state)
    cheaper = not water_detour and any(name in CONSERVATION_BLOCKS for name in names)
    reserve = exit_reserve or 0
    if cheaper and wear >= 4 and all(name in AIR or name in CONSERVATION_BLOCKS for name in names):
        target = next(name for name in names if name in CONSERVATION_BLOCKS)
        post_cut_wear = wear - remaining
        if (post_cut_wear >= reserve + _PROSPECT_PICK_USES
                and (fast_pick := select_conservation_pick(state, target, picks, fast_pick_reserve=reserve))
                and post_cut_wear >= _known_diamond_wear_required(state, bare(state.st.get("dimension")))):
            # A singleton also prevents cheap-pick restocking inside the staircase or branch primitive.
            card_hit("C-1044", f"常规岩层使用余量充足的 {fast_pick}，跳过石镐省镐及补镐")
            return frozenset({fast_pick})
        exit_stock = _exit_pick_stock(state)
        # Allow top-up before budgeting the cut, but keep room for worksite preparation and cleanup.
        if ((exit_reserve is None or exit_stock > reserve + 1)
                and low_conservation_pick_budget(state, CONSERVATION_PICKS)):
            reserved = {(x, z) for x, _, z in chain(path, cuts)}
            if exit_reserve is not None and (shelter := state.get_sealed_shelter()) and _excavatable_shelter(shelter):
                reserved.update(_shelter_columns(shelter))
            restocked = yield from restock_conservation_pick(ex, state, reserved_columns=reserved)
            _fresh_inventory(ex, state)  # A worksite may have spent a dig.
            picks, wear = _terrain_pick_stock(state)
            exit_stock = _exit_pick_stock(state)
            if restocked and exit_reserve is not None:
                card_hit("C-802", "夜间干燥矿道就地补成石镐")
        if (wear >= 4 and exit_stock > remaining + reserve
                and (tool := select_conservation_pick(
                    state, target, CONSERVATION_PICKS, minimum=1, guarded=exit_reserve is not None,
                ))):
            if wear < max(8, reserve) or (exit_reserve is not None and wear <= remaining + reserve):
                card_hit("C-802", "常规岩层使用石或铜镐承担开凿和出口预算")
            card_hit("C-491", f"常规开凿按 {tool} 预算，保留铁级镐及出口耐久")
            return picks.union(CONSERVATION_PICKS)
    if exit_reserve is not None:
        # The gateway may auto-select another pick; budget confirmed stock, not the held mirror.
        if wear <= remaining + exit_reserve:
            raise MiningToolUnavailable("开凿须保留原出口的镐耐久")
        return picks.union(CONSERVATION_PICKS) if cheaper else picks
    if wear <= remaining + 12 and state.count("iron_ingot") >= IRON_PICK_INGOTS:
        reserved = {(x, z) for x, _, z in (*path, *cuts)}
        restocked = yield from try_craft_spare_iron_pick(ex, state, reserved_columns=reserved, can_carve=wear > 1)
        _fresh_inventory(ex, state)  # A failed worksite may have cost one dig.
        picks, new_wear = _terrain_pick_stock(state)
        if restocked:
            if new_wear <= max(wear, remaining):
                raise MiningToolUnavailable("井下补镐后未确认可用铁镐耐久，停止开凿")
            card_hit("C-413", "井下就地补铁镐，确认耐久增加后继续采钻")
            return picks.union(CONSERVATION_PICKS) if cheaper else picks
        wear = new_wear
    if wear <= remaining:
        raise MiningToolUnavailable("开凿可能耗尽采钻所需的铁镐耐久，请补镐")
    return picks.union(CONSERVATION_PICKS) if cheaper else picks


def _rejoin_path_tip(ex, state, path, *, scope, epoch) -> Generator[dict, None, bool]:
    """Reclaiming a work table can leave the bot behind the planned cut."""
    status = _safe_status(ex, state, "overworld")
    if not _same_descent_context(ex, state, scope, epoch):
        raise Replan("采钻备镐期间角色状态变化或安全抢占")
    actual, tip = _cell(status["pos"]), path[-1]
    if actual == tip:
        return False

    error = f"采钻备镐后未能安全返回阶梯末端: actual={actual} expected={tip}"
    start = next((i for i in range(len(path) - 2, -1, -1) if path[i] == actual), None)
    if start is None:
        raise Replan(error)
    src = tuple(status["pos"])
    for i in range(start, len(path) - 1):
        target = path[i + 1]
        if not _stair_edge(path[i], target):
            raise Replan(error)
        dest = _center(target)
        if not (yield from _walk_edge(
            ex, state, src, dest, dim="overworld", scope=scope, epoch=epoch, single_step=True,
            reason="diamond_restock_rejoin",
        )):
            raise Replan(error)
        src = dest
    status = _safe_status(ex, state, "overworld")
    if _cell(status["pos"]) != tip or not _same_descent_context(ex, state, scope, epoch):
        raise Replan(error)
    return True


def _use_prospect_lava(ex, state, status, sources):
    completed = {bare(adv) for adv in state.completed_advancements}
    if "story/lava_bucket" not in completed and not state.count("lava_bucket"):
        collected = (yield from try_fill_mine_lava(
            ex, state, status, sources=sources, reserve_for_water=True,
        )) if sources else None
        if collected is not None and collected[1] < SURFACE_LAVA_MIN_Y:
            card_hit("C-982", "挖钻途中就地装岩浆桶")
        if not state.count("lava_bucket"):
            # C-1529: the live five-block scan missed a recorded source in the same mine.
            from .lava_opportunity import run_opportunistic_lava
            yield from run_opportunistic_lava(ex, state)
    if "story/form_obsidian" not in completed and not state.count("obsidian"):
        wanted = 1
    elif "story/enchant_item" not in completed and not state.count("enchanting_table"):
        wanted = 4
    else:
        return
    if sources or not state.count("water_bucket"):
        yield from try_cast_mine_obsidian(ex, state, state.st, wanted, sources=sources)
    else:
        # C-1529: the live five-block scan missed a remembered source beside this branch.
        from .lava_opportunity import cast_opportunity_obsidian
        yield from cast_opportunity_obsidian(ex, state)


def _nearby_loot(ex, state, goals: dict[str, int], status):
    """Only open exposed containers from the observed stance, and operate a single slot action."""
    for pos in _nearby(ex, state, CONTAINERS, radius=4, limit=3):
        dimension = bare(status.get("dimension"))
        current = _safe_status(ex, state, dimension or None)
        if not _in_reach(ex, current, pos, reach=3):
            continue
        block = _dry_name(mining_block(ex, pos))
        if block not in CONTAINERS:
            continue
        target = {"pos": list(pos)}
        try:
            view = yield from window_view(ex, target)
        except Replan as exc:
            code, _ = failure(exc)
            if code in {"out_of_reach", "path_not_found", "cannot_interact", "not_loaded", "no_window", "stalled"}:
                yield rec("window_view", target=target, error_code=code)
                continue
            raise
        current = _safe_status(ex, state, dimension or None)
        if (not is_storage_window(view, block) or _cell(current["pos"]) != _cell(status["pos"])
                or not _in_reach(ex, current, pos, reach=3)):
            continue
        for item, goal_qty in goals.items():
            available = window_amount(view, "container", item)
            take = min(available, goal_qty - state.count(item))
            if take > 0:
                taken = yield from take_container_item(ex, state, target, "container", item, take, view=view)
                if state.count(item) >= goal_qty:
                    return
                if taken.get("inventory_full"):
                    raise Replan(
                        f"从容器取出 {item} 时背包已满（inventory_full，本次实收 {taken['count']} 个，"
                        f"现持 {state.count(item)}/{goal_qty}），剩余物品留在容器内，请先腾出空位"
                    )
                view = taken["view"]


def _roofed_ore_cell(ex, cell):
    roof = _dry_name(mining_block(ex, _above(cell, 2), force=True))
    return roof in _BONUS_STABLE or (
        roof == "air" and _dry_name(mining_block(ex, _above(cell, 3), force=True)) in _BONUS_STABLE
    )


def _recover_ore_drop(
    ex, state, pos, item, before, stand_cell, protected, *, scope, epoch, hp, last_hurt,
    allow_step=True, check_night_worksite=None,
):
    primary = item == "diamond"
    label = "主钻" if primary else "副矿"
    kind = "diamond_ore" if primary else "bonus_ore"

    def dig_approach_cell(cell):
        # 规范 §4.2：/dig 会先走近到可挖距离再落镐，落镐前记录的站位可能已经过期。
        # 只放行「朝本次矿块走近不超过两格、且仍在该矿块可采范围内」的已核验干燥站位。
        return (max(abs(cell[0] - stand_cell[0]), abs(cell[2] - stand_cell[2])) <= 2
                and abs(cell[1] - stand_cell[1]) <= 1
                and max(abs(cell[0] - pos[0]), abs(cell[1] - pos[1]), abs(cell[2] - pos[2])) <= 4)

    def checked_stance(*allowed):
        status = _safe_status(ex, state, "overworld")
        cell = _cell(status["pos"])
        approached = cell not in allowed and dig_approach_cell(cell)
        if ((cell not in allowed and not approached)
                or state.world_scope() != scope or ex._preempt_epoch != epoch
                or state.hp < hp or state.last_hurt_at > last_hurt):
            raise Replan(f"{label}掉落未入包，挖掘后安全站位或健康状态已变化")
        # 挖到矿前的清障可能把原路阶挖空，但当前站位已由 _safe_status 核验；
        # 拾取与回退每一步都还要过 safe_cell，不能因此丢掉已经挖出来的主钻。
        stale_tread = not all(_standing(ex, step) for step in protected[-2:])
        if approached:
            card_hit("C-1467", f"{label}挖掘时服务端先走近到 {cell}，按新站位继续复核掉落")
        elif stale_tread:
            card_hit("C-1467", f"{label}清障后原路阶已不可站，按已核验站位继续复核掉落")
        if check_night_worksite is not None and is_night_shelter_window(status):
            check_night_worksite(status)
        return status

    checked_stance(stand_cell)
    if not primary:
        card_hit("C-792", "副矿掉落未入包且仍在安全原站位，等 0.5 秒鲜读背包")
    sleep(0.5)
    checked_stance(stand_cell)
    _fresh_inventory(ex, state)
    if state.count(item) > before:
        return True

    yield rec(f"{kind}_drop_pending", pos=list(pos), item=item, dimension="overworld")
    if empty_slot_count(state) == 0 and not _ore_stack_room(state.inventory, item):
        checked_stance(stand_cell)
        card_hit("C-893", f"{label}掉落延迟复核仍满包，原地清出一格再判断能否拾取")
        if stand_cell[1] <= DIAMOND_SHAFT_RESUME_Y:
            memo = _world_memo(state)
            shaft = memo.get_mine_shaft() if memo is not None else None
            yield from _ensure_ore_space(
                ex, state, item, optional=True, shaft_local=True,
                protected=chain(protected, saved_shaft_route(shaft)),
                shaft=_cell(shaft["entry"]) if shaft is not None else protected[0] if protected else stand_cell,
            )
        else:
            yield from drop_junk_in_place(ex, state, target_slots=1)
        checked_stance(stand_cell)
        if state.count(item) > before:
            return True
    if not allow_step or not ((empty_slot_count(state) or 0) > 0 or _ore_stack_room(state.inventory, item)):
        return False
    deadline = monotonic() + 4.0

    def safe_cell(cell, night):
        return _standing(ex, cell, force=True) and (
            not night or (_roofed_ore_cell(ex, cell) and safe_horizontal_cell(
                ex, cell, solid=_BONUS_STABLE, avoid_caves=True, force=True, require_observed=True,
            ))
        )

    def clear_edge(current, target):
        if current[1] == target[1]:
            return True
        lower = current if current[1] < target[1] else target
        return _dry_name(mining_block(ex, _above(lower, 2), force=True)) in AIR

    def approach(drop_pos):
        status = checked_stance(stand_cell)
        x, y, z = drop_cell = _cell(drop_pos)
        sx, sy, sz = stand_cell
        gap = abs(x - sx) + abs(z - sz)
        ore_dist = math.dist(pos, drop_cell)
        if not (1 <= gap <= 5 and ore_dist <= 3.5 and sy - 1 <= y <= sy + 1):
            return False

        steps = [stand_cell]
        attempted = False
        for _ in range(3):
            night = is_night_shelter_window(status)
            current = steps[-1]
            if (night and check_night_worksite is None) or not safe_cell(current, night):
                break
            cx, cy, cz = current
            remaining = abs(x - cx) + abs(z - cz)
            candidates = sorted(
                ((cx + dx, ty, cz + dz) for dx, dz in CARDINALS
                 if abs(x - cx - dx) + abs(z - cz - dz) < remaining
                 for ty in range(min(y, cy), cy + 1)),
                key=lambda cell: math.dist(_center(cell), drop_pos),
            )
            target = next((cell for cell in candidates if safe_cell(cell, night) and clear_edge(current, cell)), None)
            timeout = deadline - monotonic()
            if target is None or timeout <= 0:
                break
            if not attempted:
                if not primary:
                    card_hit("C-792", f"向已观测的 {item} 掉落迈一格拾取")
                if gap > 2 or ore_dist > 2:
                    card_hit("C-883", "向超出旧近场限制的已观测矿石掉落迈步")
            if night:
                card_hit("C-883", "夜间从核验有顶干燥矿道迈步拾取")
            if len(steps) == 2:
                card_hit("C-883", "首步尚未确认入包，沿安全矿道继续迈步拾取")
            attempted = True
            yield from forage_move(ex, _center(target), rng=0, timeout=timeout,
                                   reason=f"{kind}_pickup", stop_on=("hurt", "death"))
            status = checked_stance(current, target)
            if _cell(status["pos"]) != target:
                break
            steps.append(target)
            _fresh_inventory(ex, state)
            if state.count(item) > before:
                break

        # Retrace even if the item never entered the bag. Safety interruptions still take priority.
        while len(steps) > 1:
            current = steps.pop()
            target = steps[-1]
            night = check_night_worksite is not None and is_night_shelter_window(status)
            if not safe_cell(target, night) or not clear_edge(current, target):
                raise Replan(f"{label}拾取后原路已不安全")
            yield from forage_move(ex, _center(target), rng=0, timeout=4.0,
                                   reason=f"{kind}_pickup_return", stop_on=("hurt", "death"))
            status = checked_stance(target)
        return attempted

    yield from collect_visible_drops(ex, state, {item}, deadline=deadline, radius=4, max_targets=1, approach=approach)
    checked_stance(stand_cell)
    return state.count(item) > before


def collect_bonus_ores(
    ex,
    state,
    *,
    protected=(),
    tried=None,
    max_blocks: int = 2,
    radius: int = 6,
    observed=None,
    lapis_quota: bool = True,
    redstone_quota: bool = False,
    redstone_limit: int = _REDSTONE_QUOTA_BLOCKS,
    keep_last_pick: bool = False,
    optional_space: bool = False,
    dig_guard=None,
    night_enclosed: bool = False,
) -> Generator[dict, None, int]:
    """Spend bounded ore quotas separately; lapis needs a confirmed pickup within two breaks."""
    status = _safe_status(ex, state, "overworld")
    origin = _cell(status["pos"])
    needs_lapis = state.count("lapis_lazuli") < 3
    prioritize_lapis = lapis_quota and needs_lapis and origin[1] <= 0
    redstone_allowed = (origin[1] <= _REDSTONE_MAX_Y and redstone_limit > 0
                        and state.count("redstone") < _REDSTONE_TARGET
                        and (night_enclosed or not is_night_shelter_window(status)))
    prioritize_redstone = redstone_quota and redstone_allowed
    if origin[1] > 0:
        max_blocks = 0
    if max_blocks <= 0 and not (prioritize_lapis or prioritize_redstone):
        return 0
    if observed is not None:
        raw_blocks = observed.get("blocks") or ()
    else:
        lapis = scan_blocks(ex, state, LAPIS_ORES, radius=radius, limit=4, verify=False) if prioritize_lapis else {}
        redstone = scan_blocks(
            ex, state, REDSTONE_ORES, radius=radius, limit=4, verify=False,
        ) if prioritize_redstone else {}
        ordinary_types = (
            REDSTONE_ORES if needs_lapis else BONUS_ORES
        ) if redstone_allowed and not prioritize_redstone else (None if needs_lapis else LAPIS_ORES)
        ordinary = scan_blocks(
            ex, state, ordinary_types, radius=radius, limit=max(4, max_blocks * 2),
        ) if max_blocks > 0 and ordinary_types else {}
        raw_blocks = chain(lapis.get("blocks") or (), redstone.get("blocks") or (), ordinary.get("blocks") or ())
    candidates: list[tuple[tuple[int, int, int], str]] = []
    seen_pos: set[tuple[int, int, int]] = set()
    for block in raw_blocks:
        bname = bare(block.get("name"))
        raw_pos = block.get("pos")
        if bname not in BONUS_ORES or not raw_pos or len(raw_pos) != 3:
            continue
        pos = _cell(raw_pos)
        if pos not in seen_pos:
            seen_pos.add(pos)
            candidates.append((pos, bname))
    if not candidates:
        return 0
    memo = _world_memo(state)
    if memo is not None:
        for pos, bname in candidates:
            category, _, _ = _BONUS_ORE_INFO[bname]
            memo.record_seen(
                category,
                bname,
                pos,
                dimension="overworld",
                dist=eye_to_block_dist(status, pos),
            )
    candidates.sort(key=lambda item: (
        not (prioritize_lapis and item[1] in LAPIS_ORES), eye_to_block_dist(status, item[0]), item[0],
    ))
    tried_set = tried if tried is not None else set()
    vc = _voxel_cache(state)
    mined = 0
    mined_lapis = False
    lapis_attempts = 0
    mined_redstone = 0
    for pos, bname in candidates:
        use_lapis_quota = needs_lapis and bname in LAPIS_ORES
        is_redstone = bname in REDSTONE_ORES
        use_redstone_quota = is_redstone and prioritize_redstone
        if is_redstone and (not redstone_allowed or mined_redstone >= min(redstone_limit, _REDSTONE_QUOTA_BLOCKS)
                            or state.count("redstone") >= _REDSTONE_TARGET
                            or _terrain_pick_stock(state)[1] <= _PROSPECT_PICK_USES):
            continue
        if use_lapis_quota:
            if not prioritize_lapis or mined_lapis or lapis_attempts >= 2:
                continue
        elif not use_redstone_quota and mined >= max_blocks:
            continue
        if pos in tried_set:
            continue
        if vc is not None and vc.is_unreachable("mine_diamond", pos, dimension="overworld", stance_cell=origin):
            continue
        if not (_in_reach(ex, status, pos, reach=DIG_EYE_REACH)
                and _safe_side_cut(ex, origin, pos, protected, materials=BONUS_ORES)):
            continue
        pick = _pick(_fresh_inventory(ex, state), _IRON_PICKS, 1)
        if pick is None:
            break
        if keep_last_pick and _terrain_pick_stock(state)[1] <= 1:
            break  # Leave a diamond-capable pick for the main target.
        if use_lapis_quota and full_without_pickup_stack(state, ("lapis_lazuli",)):
            card_hit("C-623", "lapis_skip_full_bag：满包且无可并堆青金石，保留矿块和配额")
            yield rec("lapis_skip_full_bag", pos=list(pos))
            continue
        tried_set.add(pos)
        yield from equip_item(ex, state, pick, min_durability=1)
        category, family, drop_item = _BONUS_ORE_INFO[bname]
        _fresh_inventory(ex, state)
        if not (yield from _ensure_ore_space(ex, state, drop_item, optional=optional_space or use_redstone_quota)):
            break
        stand = _safe_status(ex, state, "overworld")
        stand_cell = _cell(stand["pos"])
        if is_redstone and (stand_cell[1] > _REDSTONE_MAX_Y
                            or (not night_enclosed and is_night_shelter_window(stand))
                            or state.count("redstone") >= _REDSTONE_TARGET
                            or _terrain_pick_stock(state)[1] <= _PROSPECT_PICK_USES):
            continue
        if not (_in_reach(ex, stand, pos, reach=DIG_EYE_REACH)
                and _safe_side_cut(ex, stand_cell, pos, protected, materials=BONUS_ORES)):
            status = stand
            origin = stand_cell
            continue
        if dig_guard is not None and not dig_guard(pos, bname):
            continue
        before = state.count(drop_item)
        if use_lapis_quota:
            lapis_attempts += 1
        scope, epoch, hp, last_hurt = state.world_scope(), ex._preempt_epoch, state.hp, state.last_hurt_at
        try:
            yield from mine_block_batch(
                ex,
                state,
                (pos,),
                block_types=family,
                drop=drop_item,
                count=1,
                max_blocks=1,
            )
        except DropNotCollected:
            recovered = yield from _recover_ore_drop(
                ex, state, pos, drop_item, before, stand_cell, protected,
                scope=scope, epoch=epoch, hp=hp, last_hurt=last_hurt,
            )
            if recovered:
                yield rec("bonus_ore_drop_recovered", pos=list(pos), item=drop_item,
                          gained=state.count(drop_item) - before, dimension="overworld")
            elif memo is not None:
                # The source block is gone; leave a clue only for an unconfirmed pickup.
                memo.record_seen(category, bname, pos, dimension="overworld",
                                 status="depleted", tag=f"drop_pending:{drop_item}")
        else:
            recovered = True
        if memo is not None and recovered:
            memo.mark_depleted(pos, dimension="overworld", category=category)
        if use_lapis_quota:
            if recovered and (lapis_after := state.count(drop_item)) > before:
                mined_lapis = True
                card_hit("C-623", f"使用独立青金石配额挖出 {bname}，当前持有 {lapis_after}")
            else:
                card_hit("C-623", "青金石掉落未入包，未消耗配额")
        elif not use_redstone_quota:
            mined += 1
        if is_redstone:
            mined_redstone += 1
            if use_redstone_quota:
                card_hit("C-804", f"使用独立红石配额顺采 {bname}，当前持有 {state.count('redstone')} 红石")
        status = _safe_status(ex, state, "overworld")
        origin = _cell(status["pos"])
        if use_lapis_quota and origin != stand_cell:
            raise Replan("顺采青金石后未保持已核验的矿道站位")
        if use_redstone_quota and origin != stand_cell:
            raise Replan("顺采红石后未保持已核验的矿道站位")
    return mined + int(mined_lapis) + (mined_redstone if prioritize_redstone else 0)


def _can_work_local_diamonds(state, st, dimension: str, wear: int) -> bool:
    if not wear or dimension != "overworld" or not st.get("pos"):
        return False
    origin = _cell(st["pos"])
    if wear <= _MAX_TERRAIN_CUT_USES and origin[1] > _DEEP_LOCAL_ORE_Y:
        return False
    memo = _world_memo(state)
    if memo is None:
        return False
    vc = _voxel_cache(state)
    # The ledger is only a hint. Execution still verifies the ore, line of sight and safe footing.
    return any(
        entry.status != "unreachable" and entry.block in DIAMOND_ORES
        and eye_to_block_dist(st, entry.pos) <= DIG_EYE_REACH
        and (vc is None or not vc.is_unreachable("mine_diamond", entry.pos, dimension=dimension, stance_cell=origin))
        for entry in memo.query("diamond_ore", dimension=dimension)
    )


def _saved_diamond_wear(entry) -> int:
    uses = (entry.tag or "").removeprefix(_DIAMOND_WEAR_TAG)
    return int(uses) if uses.isascii() and uses.isdecimal() else 0


def _low_wear_diamond_target(state, st, dimension, wear, *, exit_reserve=0) -> Cell | None:
    """Pick one affordable observed ore, not permission to start a new prospect."""
    if (not _ORE_PICK_RESERVE <= wear < _PROSPECT_PICK_USES or dimension != "overworld"
            or not st.get("pos") or (memo := _world_memo(state)) is None):
        return None
    total = _exit_pick_stock(state)
    origin = _cell(st["pos"])
    vc = _voxel_cache(state)
    reach = _NIGHT_ORE_REACH if is_night_shelter_window(st) else _ORE_GUIDANCE_REACH
    considered = set()
    for category in (_KNOWN_DIAMOND, "diamond_ore"):
        for entry in memo.query(category, dimension=dimension, origin=st["pos"]):
            ore = entry.pos
            if (ore in considered or entry.block not in DIAMOND_ORES or eye_to_block_dist(st, ore) > reach
                    or memo.is_blocked(ore, dimension=dimension, category="diamond_ore")
                    or memo.is_blocked(ore, dimension=dimension, category=_KNOWN_DIAMOND)
                    or (vc is not None and vc.is_unreachable(
                        "mine_diamond", ore, dimension=dimension, stance_cell=origin,
                    ))):
                continue
            considered.add(ore)
            estimated = max(_ORE_PICK_RESERVE, _ore_wear_needed(origin, ore)) + exit_reserve
            required = max(_saved_diamond_wear(entry), estimated)
            if total >= required:
                return ore
    return None


def _known_diamond_wear_required(state, dimension: str) -> int:
    """Combined approach and exit budget recorded for nearby deferred ore."""
    st = state.st
    if dimension != "overworld" or not st.get("pos") or (memo := _world_memo(state)) is None:
        return 0
    required = 0
    for entry in memo.query(_KNOWN_DIAMOND, dimension=dimension):
        if ((budget := _saved_diamond_wear(entry)) > required
                and eye_to_block_dist(st, entry.pos) <= _ORE_GUIDANCE_REACH
                and not memo.is_blocked(entry.pos, dimension=dimension, category="diamond_ore")):
            required = budget
    return required


def _mining_wear_ready(state, dimension: str, wear: int) -> bool:
    if _low_wear_diamond_target(state, state.st, dimension, wear) is not None:
        card_hit("C-1212", "残镐采钻派发使用石级以上总耐久，不先补铁镐")
        return True
    required = _known_diamond_wear_required(state, dimension)
    if wear < required and (wear < _ORE_PICK_RESERVE or _exit_pick_stock(state) < required):
        card_hit("C-787", "已保留近场钻矿的预算仍未满足，转入补镐前置")
        return False
    ready = wear >= _PROSPECT_PICK_USES or _can_work_local_diamonds(state, state.st, dimension, wear)
    if ready and wear < required:
        card_hit("C-1212", "已记钻矿的近接及出口预算由石级以上镐共同承担，不先补铁镐")
    return ready


def diamond_mining_supplied(state, missing: int, dimension: str) -> bool:
    """Budget the whole carried iron tier, without counting the held mirror or uncrafted tools."""
    if missing <= 0:
        return True
    _, wear = _terrain_pick_stock(state, assume_full=True)
    if _mining_wear_ready(state, dimension, wear):
        return True
    if dimension and _known_stored_diamonds(state, dimension) >= missing:
        return True
    if wear:
        card_hit("C-661", f"剩余铁级镐耐久 {wear} 不足以派发采钻，转入补镐前置")
    return False


def diamond_night_site(state, st) -> bool:
    """Use cached evidence only; execution still rechecks footing, enclosure and seals."""
    return (not _stance_cooling(state) and _diamond_night_enclosure(state, st)
            and safe_for_night_work(state, st, clear_dist=12.0, verify_isolation=True))


def _diamond_night_enclosure(state, st) -> bool:
    if (_world_block(st) or bare(st.get("dimension")) != "overworld" or not st.get("pos")
            or st.get("on_ground") is not True):
        return False
    if (shelter := shelter_at_stance(state, st)) is not None:
        return (_excavatable_shelter(shelter) and state.is_in_sealed_shelter()
                and not shelter_mining_safety_pause(state, shelter))
    here = _cell(st["pos"])
    shelter = _shelter_trail(state, st)[0]
    if shelter is not None and shelter_mining_safety_pause(state, shelter):
        return False
    camp = diamond_camp(state)
    if camp is not None and route_ready(camp) and here[1] <= CAMP_MAX_Y:
        route = camp_route(camp)
        if route and here in route:
            return True
    if (shaft := _world_memo(state).get_mine_shaft(dimension="overworld")) is not None:
        if here[1] < shaft["entry"][1] and (
            here == _cell(shaft["lowest_pos"]) or here in shaft_waypoints(state, shaft, target_y=here[1])
        ):
            return True
    # Depth below a surface marker alone does not distinguish a tunnel from a ravine.
    if shelter is not None:
        return _excavatable_shelter(shelter)
    return any(
        here[1] < _cell(trail[0])[1] and any(_cell(wp) == here for wp in trail[1:])
        for trail in recorded_mine_waypoints(state)
    )


_NIGHT_HOSTILE_BLOCK = "夜间矿道作业有同层近敌或未确认隔层"
_NIGHT_HOSTILE_REACH = 8.0


def _night_hostile_distance(st) -> float | None:
    """Read the nearest hostile distance: prefer the 3D position over the reported field."""
    hostile = st.get("nearest_hostile")
    if not isinstance(hostile, Mapping):
        return None
    pos, mob_pos = st.get("pos"), hostile.get("pos")
    if (isinstance(pos, (list, tuple)) and len(pos) >= 3
            and isinstance(mob_pos, (list, tuple)) and len(mob_pos) >= 3):
        try:
            return math.dist(tuple(float(axis) for axis in pos[:3]),
                             tuple(float(axis) for axis in mob_pos[:3]))
        except (TypeError, ValueError):
            pass
    raw = hostile.get("dist")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        return float(raw)
    return None


def _diamond_night_work_blocker(ex, state, st, *, min_hp=14.0, verified_tread=None, verify_isolation=False) -> str:
    reason, waived = night_work_safety(
        state, st, clear_dist=12.0, min_hp=min_hp, client=ex.client, verified_tread=verified_tread,
        verify_isolation=verify_isolation,
    )
    if reason == "hostile_clearance":
        distance = _night_hostile_distance(st)
        if distance is not None and distance > _NIGHT_HOSTILE_REACH:
            card_hit("C-1554", "近敌在 8 格外，夜间矿道不再因它停")
            return ""
        from .night_mine_threat import isolated_night_mine_hostiles
        from .night_shelter import _NIGHT_MINE_FULL_BLOCKS

        if isolated_night_mine_hostiles(ex.client, state, st, radius=8.0, min_dist=0.0,
                                        full_blocks=_NIGHT_MINE_FULL_BLOCKS):
            card_hit("C-1554", "近敌已由封闭连通域证实隔墙/无通路，夜间矿道继续作业")
            return ""
        return _NIGHT_HOSTILE_BLOCK
    if reason:
        return "夜间矿道作业安全条件已变化"
    if waived:
        card_hit("C-588", "钻石作业继续：已确认近敌与覆盖站位高差至少四格")
    return ""


def _excavatable_shelter(info):
    return bool(info.get("cap") and not info.get("opening")
                and info.get("kind") not in ("surface_box", "spawn_shelter"))


def _shelter_trail(state, st):
    """Keep the exit reserve in force in workings connected to the sealed pit."""
    info = state.get_sealed_shelter()
    if not info or not info.get("pos") or info.get("dim") != bare(st["dimension"]):
        return None, (), False
    root, here = _cell(info["pos"]), _cell(st["pos"])
    for trail in reversed(tuple(recorded_mine_waypoints(state, shelter=True))):
        if _cell(trail[0]) != root:
            continue
        for i, wp in enumerate(trail[1:], 1):
            if _cell(wp) == here:
                return info, trail[:i + 1], i == len(trail) - 1
    return None, (), False


def _remember_sealed_diamond_descent(ex, state, memo, shelter, route, *, scope, epoch):
    if len(route) < 2 or _cell(route[-1])[1] > DIAMOND_SHAFT_RESUME_Y:
        return False
    root = _cell(shelter["pos"])
    if (_cell(route[0]) != root or root[1] - _cell(route[-1])[1] < DEEP_SHAFT_MIN_DROP
            or not _same_descent_context(ex, state, scope, epoch)):
        return False
    previous = memo.get_mine_shaft(dimension="overworld") if memo is not None else None
    # The pit tread is the walked entrance, not the cap or a proposed dawn exit.
    saved = remember_shaft_descent(
        ex, state, route, scope=scope, epoch=epoch, surface_entry=True, checkpoint=True,
    )
    if saved is not None and memo is not None and memo.get_mine_shaft(dimension="overworld") != previous:
        card_hit("C-867", "避难坑下探达到深井门槛，保存实走阶梯与最低落脚")
    return saved is not None


def _remember_covered_diamond_descent(ex, state, route, *, shelter, scope, epoch):
    if (scope[0] != "overworld" or len(route) < 2 or route[-1][1] > DIAMOND_SHAFT_RESUME_Y
            or not _same_descent_context(ex, state, scope, epoch)):
        return
    memo = _world_memo(state)
    previous = memo.get_mine_shaft()
    tip = route[-1]
    recorded = memo.mine_tread_recorded(tip)
    if shelter is not None:
        _remember_sealed_diamond_descent(ex, state, memo, shelter, route, scope=scope, epoch=epoch)
    else:
        remember_shaft_descent(ex, state, route, scope=scope, epoch=epoch, surface_entry=False, checkpoint=True)
    if not _same_descent_context(ex, state, scope, epoch):
        return
    if memo.get_mine_shaft() != previous:
        card_hit("C-1623", "覆盖采钻退出时保存实走的深层主井延伸")
    elif not recorded:
        if not memo.mine_tread_recorded(tip):
            if len(set(route)) != len(route) or not all(_stair_edge(a, b) for a, b in zip(route, route[1:])):
                return
            # No proven entrance: keep the walked segment without promoting a new primary shaft.
            memo.remember_mine_segment(route[0], route=route)
        card_hit("C-1623", "覆盖采钻退出时将已走干阶保存在矿道网")


def _shelter_columns(info):
    reserved = [info["pos"], info["cap"], *_seal_cells(info),
                *info.get("exit_cells", ()), *info.get("work_stations", {}).values()]
    if (anchor := (info.get("exit_plan") or {}).get("anchor_cell")) is not None:
        reserved.append(anchor)
    return {(x, z) for x, _, z in map(_cell, reserved)}


def _require_diamond_shelter_seal(ex, state, shelter, st):
    current = state.get_sealed_shelter()
    if (not current or current.get("opening") or not current.get("cap")
            or any(current.get(key) != shelter.get(key) for key in ("pos", "cap", "entered_at"))
            or not shelter_seals_intact(ex, state, shelter)):
        raise Replan("钻石作业时避难所封口已无法确认")
    if not is_night_shelter_window(st):
        raise DiamondStanceUnconfirmed("避难所已到黎明出洞时段")


def _leave_diamond_shelter(ex, state, shelter):
    if not shelter.get("opening") and not should_open_shelter(state, state.st):
        raise Replan("尚未确认黎明出洞条件")
    yield from NightShelter().run(ex, state)
    status = _settled_status(ex, state, "overworld")
    # Mine plugs reopen the route from the same tread; a shelter pit still requires an exit move.
    if (state.get_sealed_shelter() is not None
            or (shelter.get("kind") != MINE_SHELTER and _cell(status["pos"]) == _cell(shelter["pos"]))):
        raise Replan("尚未确认离开避难坑")
    return status


def _in_primary_workings(state, cell, anchors):
    return cell in anchors or any(
        cell in cells and not anchors.isdisjoint(cells)
        for trail in recorded_mine_waypoints(state)
        if (cells := {_cell(wp) for wp in trail})
    )


def _connected_shaft_air(state, origin, primary_cells):
    """Only shield air from workings that share a recorded tread with this route."""
    connected = {origin}
    pending = [primary_cells, *({_cell(wp) for wp in trail} for trail in recorded_mine_waypoints(state))]
    while pending:
        unjoined = []
        for cells in pending:
            if connected.isdisjoint(cells):
                unjoined.append(cells)
            else:
                connected.update(cells)
        if len(unjoined) == len(pending):
            break
        pending = unjoined
    connected.remove(origin)
    return {_above(cell, dy) for cell in connected for dy in (0, 1, 2)}


_DAWN_PIT_BLOCK = "避难所已到黎明出洞时段，请先拆封离坑再采钻"


def _mining_safety_block(state, st, *, covered=False) -> str:
    if reason := _world_block(st):
        return reason
    raw_hp = st.get("health", 20.0)
    hp = float(raw_hp) if isinstance(raw_hp, (int, float)) and not isinstance(raw_hp, bool) and math.isfinite(raw_hp) else 20.0
    if hp <= 8.0 and not has_equipped_armor(state) and state.count("shield") < 1:
        return f"低血量无甲无盾(hp={hp:.1f}<=8.0)，暂缓下探深层采钻，优先补粮回血"
    if st.get("on_ground") is not True or _stance_hazard(st):
        card_hit("C-383", "采钻派发前拦截未落地、涉水、岩浆、着火或骑乘状态")
        return "采钻前须在安全干地落地，不能涉水、触岩浆、着火或骑乘"
    if is_night_shelter_window(st):
        if not diamond_night_site(state, st):
            if (covered and shelter_at_stance(state, st) is None
                    and safe_for_night_work(state, st, clear_dist=12.0, min_hp=10.0, verify_isolation=True)):
                recorded = is_in_known_mine(state, st["pos"], require_record=True)
                if not recorded and not deep_covered_mine_entry(state, st["pos"]):
                    return "夜间采钻须从已知安全矿道或封口避难坑开始"
                attached = _shelter_trail(state, st)[0]
                if attached is not None and shelter_mining_safety_pause(state, attached):
                    return "封口矿道正在等待安全状态稳定"
                if not recorded:
                    card_hit("C-1623", "覆盖采钻放行通过安全复核的深层未登记矿道")
                return ""  # Only the planner's restricted execution path accepts this stance.
            return "夜间采钻须从已知安全矿道或封口避难坑开始"
    elif (shelter := shelter_at_stance(state, st)) is not None and not shelter.get("exit_plan"):
        card_hit("C-778", "白天仍在避难坑，拦截采钻派发")
        return _DAWN_PIT_BLOCK
    return ""


_StanceKey = tuple[tuple[str, int, int], Cell]
_STANCE_COOLDOWN_S = 120.0
_NIGHT_HOSTILE_COOLDOWN_S = 45.0
_LAST_STANCE_MISS: WeakKeyDictionary[State, _StanceKey] = WeakKeyDictionary()
_STANCE_COOLDOWNS: WeakKeyDictionary[State, dict[_StanceKey, float]] = WeakKeyDictionary()
_ShallowChunkKey = tuple[tuple[str, int, int], int, int]
_SHALLOW_COOLDOWN_S = 300.0
# `dig_unconfirmed` is a stance-level client/server desync (API §4.2), not evidence about the
# rock; retry soon from the same shaft instead of cooling the chunk as "shallow stalled".
_DIG_UNCONFIRMED_RETRY_S = 20.0


@dataclass(frozen=True, slots=True)
class _ShallowStall:
    entry: Cell
    y: int
    cool_until: float = 0.0


_SHALLOW_STALLS: WeakKeyDictionary[VoxelCache, dict[_ShallowChunkKey, _ShallowStall]] = WeakKeyDictionary()
_SHALLOW_REDIRECTS: WeakKeyDictionary[VoxelCache, tuple[str, int, int]] = WeakKeyDictionary()


def _shallow_chunk_key(scope: tuple[str, int, int], entry: Cell) -> _ShallowChunkKey:
    return scope, entry[0] >> 4, entry[2] >> 4


def _stance_key(state) -> _StanceKey | None:
    try:
        return state.world_scope(), _cell(feet_pos(state.st))
    except Replan:
        return None


def _record_stance_cooldown(state, key: _StanceKey, seconds: float) -> None:
    now = monotonic()
    active = {cell: until for cell, until in _STANCE_COOLDOWNS.get(state, {}).items() if until > now}
    active[key] = max(active.get(key, 0.0), now + seconds)
    _STANCE_COOLDOWNS[state] = active


def diamond_stance_retry_remaining(state) -> float:
    records = _STANCE_COOLDOWNS.get(state)
    return max(0.0, records.get(_stance_key(state), 0.0) - monotonic()) if records else 0.0


def _stance_cooling(state) -> bool:
    return diamond_stance_retry_remaining(state) > 0


def nearby_deep_diamond_shaft(state) -> bool:
    st = state.st
    if bare(st.get("dimension")) != "overworld":
        return False
    try:
        here = _cell(feet_pos(st))
    except Replan:
        return False
    memo = _world_memo(state)
    shaft = memo.get_mine_shaft(dimension="overworld") if memo is not None else None
    if (shaft is not None and shaft["lowest_y"] <= DIAMOND_SHAFT_RESUME_Y
            and math.dist(here, shaft["entry"]) <= DIAMOND_SHAFT_RETURN_RADIUS):
        return True
    camp = memo.get_diamond_camp(dimension="overworld") if memo is not None else None
    if camp is None or int(camp["depth"]) > _PARTIAL_BRANCH_Y or not route_ready(camp):
        return False
    entry = camp.get("shaft_entry") or camp["pos"]
    return math.dist(here, _cell(entry)) <= DIAMOND_SHAFT_RETURN_RADIUS


def pending_diamond_retry(state) -> int | None:
    """Return the interrupted trip's original count after safety has cleared."""
    resume = diamond_resume(state)
    return resume.count if resume is not None else None


def protects_diamond_trip(state, skill) -> bool:
    """Planner-only protection; genuine hazards and time budgets still win."""
    return isinstance(skill, MineDiamond) and skill._active_trip(state).protected(state)


class _SealAtNightfall(Replan):
    """Stop a daylight descent at a recorded tread before taking another step."""


@register
class MineDiamond(Skill):
    name = "mine_diamond"
    description = "优先取回可达钻石，安全下探并收集目标数量"
    params = {"count": Param(int, "本批目标库存，已有钻石抵扣", default=4, min=1, max=16)}
    goal = "acq:diamond"
    verified = "live"
    cooldown_s = 30.0  # Stance misses have a separate local backoff.
    covered_mining = False
    start_from_shelter = False
    _mine_scope: str | None = None
    deep_dark_goals: frozenset[str] = frozenset()
    _diamond_trip: DiamondTrip | None = None

    def _active_trip(self, state):
        if self._diamond_trip is None:
            self._diamond_trip = DiamondTrip(state)
        return self._diamond_trip

    def remember_danger_interruption(self, state):
        trip = self._active_trip(state)
        trip.protected(state)
        trip.remember(state, self.args["count"])

    @classmethod
    def failure_scope(cls, goal, state):
        if (shelter := mine_shelter_at_stance(state)) is not None:
            return mine_work_scope(cls.goal, shelter)
        return goal

    @property
    def attempted_scope(self):
        return self._mine_scope or self.goal

    @classmethod
    def blocked(cls, state, *, covered=False) -> str:
        st = state.snapshot()
        if is_mine_night_window(st) and (shelter := mine_shelter_at_stance(state, st)) is not None:
            return "" if mine_work_ready(state, st, shelter, _IRON_PICKS) else "封口矿段暂无可安全采钻的支线"
        held = state.count("diamond")
        if _stance_cooling(state):
            return "同格采钻站位失败冷却，先出洞或换位"
        if reason := _mining_safety_block(state, st, covered=covered):
            if held:
                card_hit("C-226", "已有钻石不再跳过采钻安全门控")
            return reason
        repair_ready = camp_pick_repair_ready(state, st)
        if held < cls.params["count"].default and not repair_ready:
            camp = diamond_camp(state)
            if camp is not None and st.get("pos"):
                try:
                    at_surface = _cell(st["pos"])[1] >= 50
                except Replan:
                    at_surface = False
                if at_surface:
                    reason = camp_kit_block(state)
                    if reason:
                        card_hit("C-1528", f"钻石层营地补给未齐：{reason}")
                        return reason
                    if waived := camp_kit_waived(state):
                        card_hit("C-1528", f"营地补给连续 2 次补不齐（{'、'.join(waived)}），带现有物资下井")
        # Class gate checks the smallest batch; the instance checks its actual count.
        if not diamond_mining_supplied(state, cls.params["count"].min - held, bare(st.get("dimension"))):
            if repair_ready:
                card_hit("C-1508", "铁镐已损坏但营地铁锭与工作台齐备，就地合镐再挖")
                return ""
            if only_stone_picks(state):
                card_hit("C-1508", "背包只有石镐：挖钻石不掉落，先补铁镐")
                return "石镐挖钻石不掉落，先用铁锭合铁镐后再采钻"
            return "采钻需要耐久足够的铁镐、钻石镐或下界合金镐，请先补镐"
        return ""

    def can_start(self, state) -> bool:
        if is_mine_night_window(state.st) and (shelter := mine_shelter_at_stance(state)) is not None:
            return state.count("diamond") < self.args["count"] and mine_work_ready(state, state.st, shelter, _IRON_PICKS)
        held = state.count("diamond")
        missing = self.args["count"] - held
        if missing <= 0:
            return True
        st = state.snapshot()
        if _stance_cooling(state) or _mining_safety_block(state, st, covered=self.covered_mining):
            return False
        if diamond_mining_supplied(state, missing, bare(st.get("dimension"))):
            return True
        if camp_pick_repair_ready(state, st):
            return True
        if held:
            card_hit("C-226", f"现持 {held} 钻不足本批 {self.args['count']} 且无可用镐，拒绝采钻")
        return False

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        if mine_shelter_at_stance(state) is not None:
            return ()  # The enclosed branch reserves its own exit durability.
        missing = args.get("count", 4) - state.count("diamond")
        dim = bare(state.st.get("dimension"))
        if missing <= 0 or (dim and _known_stored_diamonds(state, dim) >= missing):
            return ()
        picks, wear = _terrain_pick_stock(state, assume_full=True)
        if not _mining_wear_ready(state, dim, wear):
            return ()
        names = tuple(name for name in _IRON_PICKS if name in picks)
        pick = _pick(state.inventory, names, 1) or names[0]
        return ((pick, 1, "borrow"),)

    def run(self, ex, state):
        trip = self._active_trip(state)
        trip.protected(state)
        self._resume = diamond_resume(state)
        self._safety_interrupted = False
        epoch, hurt, hp = ex._preempt_epoch, state.last_hurt_at, state.hp
        try:
            yield from self._run_trip(ex, state)
        except (Replan, ApiError) as exc:
            code, detail = failure(exc)
            self._safety_interrupted |= (code in ("safety_preempted", "void_risk")
                                         or detail.get("cause", detail.get("interrupted_by")) == "hurt")
            if isinstance(exc, EnvBlocked) and exc.missing_predicate == "diamond_night_hostile_clearance":
                self._safety_interrupted = True
            raise
        finally:
            if (self._safety_interrupted or ex._preempt_epoch != epoch or state.last_hurt_at > hurt or state.hp < hp
                    or (state.safety_intent or {}).get("severity") == "urgent"
                    or state.has_contact_fire() or state.get_in_wall() is not None or _stance_hazard(state.st)):
                self.remember_danger_interruption(state)
            else:
                consume_diamond_resume(state, self._resume)

    def _run_trip(self, ex, state):
        self._mine_scope = None
        self._local_stance_failure = False
        if is_mine_night_window(state.st) and (shelter := mine_shelter_at_stance(state)) is not None:
            yield from self._mine_sealed(ex, state, shelter)
            return
        if _stance_cooling(state) and state.count("diamond") < self.args["count"]:
            raise Replan("同格采钻站位失败冷却，先出洞或换位")
        previous = _LAST_STANCE_MISS.pop(state, None)
        scope, epoch = state.world_scope(), ex._preempt_epoch
        try:
            try:
                yield from self._mine(ex, state)
            except _SealAtNightfall:
                st = state.refresh_status(ex.client, max_age_s=0)
                if mine_shelter_at_stance(state, st) is None:
                    yield from seal_mine(ex, state, st)
                st = state.refresh_status(ex.client, max_age_s=0)
                if ((shelter := mine_shelter_at_stance(state, st)) is not None
                        and mine_work_ready(state, st, shelter, _IRON_PICKS, client=ex.client)
                        and state.count("diamond") < self.args["count"]):
                    card_hit("C-967", "入夜封口确认后同一采钻技能切入封闭矿段")
                    if not deep_sealed_mine(state, st):
                        card_hit("C-1229", "浅层自家矿道封口后仍可安全下探采钻")
                    yield from self._mine_sealed(ex, state, shelter)
        except (DiamondStanceUnconfirmed, DiamondStanceBlocked):
            if _same_descent_context(ex, state, scope, epoch) and (key := _stance_key(state)) is not None:
                self._local_stance_failure = True
                if previous == key:
                    _record_stance_cooldown(state, key, _STANCE_COOLDOWN_S)
                    card_hit("C-776", "同格采钻站位失败冷却")
                else:
                    _LAST_STANCE_MISS[state] = key
            raise

    def _mine_sealed(self, ex, state, shelter):
        self._mine_scope = mine_work_scope(self.goal, shelter)
        _fresh_inventory(ex, state)
        if state.count("diamond") >= self.args["count"]:
            return
        from .night_mine_entry import follow_remembered_diamond_shaft

        deadline = monotonic() + _PROSPECT_BUDGET_S
        trip = self._active_trip(state)
        reuse = shelter.get("remembered_diamond_route")
        if reuse:
            yield from follow_remembered_diamond_shaft(
                ex, state, shelter, deadline=deadline, on_landing=lambda cell: trip.observe(state, cell),
            )
        OreRadar().scan(ex, state, state.st)
        if state.count("bucket") or state.count("water_bucket"):
            status = _safe_status(ex, state, "overworld")
            if sources := mine_lava_sources(ex, state, status):
                yield from _use_prospect_lava(ex, state, status, sources)

        def local_pickup():
            here = diamond_trip_cell(state)
            if here is not None and here[1] <= DIAMOND_SHAFT_RESUME_Y:
                trip.observe(state, here)
                yield from _ensure_ore_space(
                    ex, state, "diamond", shaft_local=True, protected=shelter["mine_cells"],
                    shaft=_cell(shelter["pos"]),
                )

        yield from local_pickup()
        done = yield from mine_enclosed_branch(
            ex, state, shelter, ores=DIAMOND_ORES, picks=frozenset(_IRON_PICKS), deadline=deadline,
            before_pickup=local_pickup, diamond_count=self.args["count"],
        )
        if not done and state.count("diamond") < self.args["count"]:
            card_hit("C-1279", "封口采钻无进展且未达标，按矿面受阻结束")
            raise EnvBlocked("封口矿段未采齐钻石且无可续掘方向", missing_predicate="covered_mining_face",
                             searched_volume="封口矿道已核验阶梯与支道", wake_on="cell_or_inventory_changed")

    def is_cooling(self, state=None) -> bool:
        return (state is not None and mine_shelter_at_stance(state) is None and _stance_cooling(state)
                or super().is_cooling(state))

    def mark_failed(self, *, cooldown_s=None) -> None:
        if not getattr(self, "_local_stance_failure", False):
            super().mark_failed(cooldown_s=cooldown_s)

    def _repair_camp_pick(self, ex, state, st):
        """Replace a broken iron pick at the diamond camp when ingots and a table are on hand."""
        if not camp_pick_repair_ready(state, st):
            return False
        from .iron_gear import CraftIronGear

        craft = CraftIronGear(item="iron_pickaxe")
        if not craft.can_start(state):
            return False
        card_hit("C-1508", "铁镐已损坏且营地铁锭与工作台齐备，就地合镐不回地面")
        try:
            yield from craft.run(ex, state)
        except Replan:
            return False
        return _pick(_fresh_inventory(ex, state), _IRON_PICKS, 1) is not None

    def _mine(self, ex, state):
        budget_s = _PROSPECT_BUDGET_S
        initial_deadline = deadline = monotonic() + budget_s
        lowest_y = math.inf
        stairs = 0
        prospect_epoch = None
        vc = _voxel_cache(state)
        shelter = None
        night_work = False
        dry_waypoints = []
        path = []
        verified_air = set()
        deep_spine = []
        deep_prospect = False
        deep_ores = set()
        deep_cut_cells = 0
        tried_spine_headings = set()
        gravel = GravelSweep()
        deep_hurt_at = state.last_hurt_at
        radar = OreRadar()
        wall_misses: set[tuple[Cell, Cell]] = set()
        wall_deferred: set[Cell] = set()
        surveyed_walls: set[Cell] = set()
        radar_target = None
        radar_misses: set[Cell] = set()

        def note_deep_ore(ore, y):
            nonlocal deadline
            if deep_prospect and y < _DEEP_LOCAL_ORE_Y and ore not in deep_ores:
                deep_ores.add(ore)
                deadline = monotonic() + _PROSPECT_BUDGET_S
                card_hit("C-968", "深层鱼骨发现新钻矿，续采掘预算")

        def known_work_air():
            return verified_air.union(_above(cell, dy) for cell in path for dy in (0, 1))

        def enclosed_ore_stance(origin):
            return (_roofed_ore_cell(ex, origin)
                    and safe_horizontal_cell(
                        ex, origin, avoid_caves=True, known_air=known_work_air(), player_cell=origin,
                        force=True, require_observed=True,
                    ))

        def stop_night_work(status, reason="夜间矿道作业安全条件已变化"):
            if reason == _NIGHT_HOSTILE_BLOCK:
                self._safety_interrupted = True
            if (not _world_block(status) and status.get("on_ground") is True
                    and not _stance_hazard(status) and status.get("pos")
                    and is_night_shelter_window(status) and (memo := _world_memo(state)) is not None):
                candidates = memo.query("diamond_ore", dimension="overworld", origin=status["pos"])
                for entry in candidates:
                    ore = entry.pos
                    if eye_to_block_dist(status, ore) > _NIGHT_DEFER_ORE_REACH:
                        continue
                    if not enclosed_ore_stance(_cell(status["pos"])):
                        break
                    name = _dry_name(mining_block(ex, ore, force=True))
                    if name not in DIAMOND_ORES:
                        continue
                    memo.record_seen(_KNOWN_DIAMOND, name, ore, dimension="overworld")
                    card_hit("C-787", "夜间作业安全检查失败，在封闭干地保留近场钻矿等天亮")
                    raise EnvBlocked(f"{reason}，保留钻矿 {ore} 待天亮回采",
                                     missing_predicate="daylight", searched_volume=f"钻矿 {ore}", wake_on="day")
            if reason == _NIGHT_HOSTILE_BLOCK and status.get("pos") and state.world_scope() == trail_scope:
                active = state.get_sealed_shelter() if shelter is not None else None
                if (active is not None and _excavatable_shelter(active)
                        and (site := _mining_site(state, active)) == _mining_site(state, shelter)):
                    active["mining_safety_pause"] = (site, reason)
                    state.set_sealed_shelter(active)
                    card_hit("C-1202", "同层近敌隔离未确认，暂停原封口矿务待避难所安全稳定")
                else:
                    _record_stance_cooldown(state, (trail_scope, _cell(status["pos"])), _NIGHT_HOSTILE_COOLDOWN_S)
                    card_hit("C-1202", "同层近敌隔离未确认，当前采钻站位冷却 45 秒")
                raise EnvBlocked(reason, missing_predicate="diamond_night_hostile_clearance",
                                 searched_volume="采钻站位周边 12 格内的敌怪及隔墙", wake_on="cooldown",
                                 retry_after_s=_NIGHT_HOSTILE_COOLDOWN_S)
            raise Replan(reason)

        def same_prospect():
            return (prospect_epoch is not None
                    and _same_descent_context(ex, state, trail_scope, prospect_epoch))

        def check_budget(*, optional=False):
            nonlocal budget_s, deadline
            now = monotonic()
            if now < deadline:
                return True
            if optional:
                return False
            # C-968's rolling deep-branch inactivity deadline is not the initial attempt budget.
            if (budget_s == _PROSPECT_BUDGET_S and deadline == initial_deadline
                    and now < (extended_deadline := initial_deadline + _DEEP_EXTENSION_S)
                    and (lowest_y <= _PARTIAL_BRANCH_Y or stairs >= 40) and same_prospect()):
                _fresh_inventory(ex, state)
                if (_terrain_pick_stock(state)[1] >= 12 and same_prospect()
                        and monotonic() < extended_deadline):
                    budget_s = DIAMOND_MAX_ATTEMPT_S
                    deadline = extended_deadline
                    card_hit("C-966", f"探钻最低 Y={lowest_y}、已下 {stairs} 级，续期 {_DEEP_EXTENSION_S:g} 秒")
                    return True
            card_hit("C-324", "到达本轮预算上限，停止继续采钻")
            raise Replan(f"采钻已用完本轮 {budget_s:g} 秒预算")

        def check_worksite(status=None, *, move_target=None):
            nonlocal night_work
            if status is None:
                status = state.refresh_status(ex.client, max_age_s=0) if night_work else state.st
            if not night_work and is_night_shelter_window(status):
                status = state.refresh_status(ex.client, max_age_s=0)
            if state.world_scope() != trail_scope:
                raise Replan("采钻期间切换维度或死亡，须重新核实矿道")
            if (tread := diamond_trip_cell(state)) is not None:
                self._active_trip(state).observe(state, tread)
            if deep_spine and (state.hp <= 8.0 or state.last_hurt_at > deep_hurt_at):
                card_hit("C-968", "深层续挖遇残血或新受伤，保留井底断点并停工")
                raise Replan("井底支道受伤或血量不足，停止采钻并保留主井")
            if (shelter is None and is_night_shelter_window(status)
                    and mine_shelter_at_stance(state, status) is not None):
                raise _SealAtNightfall("入夜已在封口矿道，切入封闭矿段作业")
            if shelter is not None:
                _require_diamond_shelter_seal(ex, state, shelter, status)
            elif not is_night_shelter_window(status):
                if night_work:
                    night_work = False
                    card_hit("C-816", "普通矿井跨黎明，解除夜工状态并继续白昼采钻")
                return
            min_hp = 10.0 if covered_work and not self.start_from_shelter else 14.0
            if not night_work and can_seal_mine(state, status):
                pos = status["pos"]
                if (shelter is None and pos[1] < DEEP_MINE_WORK_MAX_Y
                        and status.get("health", 0) >= DEEP_MINE_WORK_MIN_HP
                        and status.get("food", 0) >= DEEP_MINE_WORK_MIN_FOOD):
                    raise _SealAtNightfall("已沿深层矿道下行至黄昏，验证封口后接着挖")
                if status.get("health", 20.0) < min_hp:
                    card_hit("C-962", "血量未达敞口续挖门槛，仍可在已知矿道封口")
                card_hit("C-646", "采钻遇入夜，在记录矿道停下封口而非继续下探")
                raise _SealAtNightfall("已沿自家矿道下行至黄昏，先封口再续挖")
            # A just-cut landing is checked by the descent before it can be entered in the trail.
            here = _cell(status["pos"]) if status.get("pos") else None
            verified_tread = here if night_work and (
                here == move_target or (len(dry_waypoints) > 1 and here == _cell(dry_waypoints[-1]))
            ) else None
            if reason := _diamond_night_work_blocker(
                ex, state, status, min_hp=min_hp, verified_tread=verified_tread, verify_isolation=True,
            ):
                stop_night_work(status, reason)
            if night_work:
                return
            if not _diamond_night_enclosure(state, status):
                if (_world_block(status) or not status.get("pos") or status.get("on_ground") is not True
                        or not dry_waypoints):
                    stop_night_work(status)
                here = _cell(status["pos"])
                # The move yields before its landing is recorded in the staircase.
                on_trail = ((here == move_target and _stair_edge(_cell(dry_waypoints[-1]), here))
                            or any(here == _cell(point) for point in dry_waypoints))
                if (here[1] >= _cell(dry_waypoints[0])[1] or not on_trail or not _standing(ex, here)
                        or _natural_mine_roof(ex, status["pos"]) is not True):
                    stop_night_work(status)
            night_work = True
            card_hit("C-562", "白天深钻进入黄昏且身处安全矿道，无缝切入夜间续挖")

        def within_budget(flow, *, descending=False, preserve_prospect=False, optional=False, return_to=None):
            move_target = None
            pickup_in_progress = False
            with closing(flow):
                while True:
                    # A bounded dry detour may retrace after the deadline, but cannot start another cut.
                    away = return_to is not None and _cell(state.pos) != return_to
                    if not (pickup_in_progress or away) and not check_budget(optional=optional):
                        return
                    check_worksite(move_target=move_target)
                    if preserve_prospect and not same_prospect():
                        raise Replan("探钻期间角色状态变化或安全抢占")
                    try:
                        action = next(flow)
                    except StopIteration as done:
                        return done.value
                    move_target = (_cell(pos) if (descending or covered_work) and action["op"] == "move_to"
                                   and not action.get("error_code") and not action.get("interrupted_by")
                                   and not action.get("dimension_changed") and (pos := action.get("pos")) else None)
                    pickup_in_progress = action.get("reason") in (
                        "ore_sweep_pickup", "ore_sweep_collect_drop", "ore_sweep_return",
                        "bonus_ore_pickup", "bonus_ore_pickup_return",
                        "gravel_pickup",
                    )
                    if deep_spine and action.get("reason") == "dig_position_resync":
                        card_hit("C-1005", "深层鱼骨挖掘未确认，回原脚格后再核验")
                    yield action

        goal_qty = self.args["count"]
        _fresh_inventory(ex, state)
        initial = state.count("diamond")
        if initial >= goal_qty:
            return

        def check_relocation(status):
            check_budget()
            if (is_night_shelter_window(status) or shelter_at_stance(state, status) is not None
                    or _shelter_trail(state, status)[0] is not None):
                raise DiamondStanceUnconfirmed("夜间或封口避难坑采钻前未确认稳定站位，不换位")

        status = _settled_status(ex, state, None)
        if is_night_shelter_window(status) and mine_shelter_at_stance(state, status) is not None:
            raise _SealAtNightfall("黄昏复核已在封口矿道，不拆封续挖")
        if not is_night_shelter_window(status) and (pit := shelter_at_stance(state, status)) is not None:
            scope, epoch = state.world_scope(), ex._preempt_epoch
            with closing(_leave_diamond_shelter(ex, state, pit)) as exit_flow:
                while True:
                    check_budget()
                    if not _same_descent_context(ex, state, scope, epoch):
                        raise Replan("黎明出洞期间角色状态变化或安全抢占")
                    try:
                        action = next(exit_flow)
                    except StopIteration as done:
                        status = done.value
                        if pit.get("kind") == MINE_SHELTER:
                            anchor = _cell(pit["pos"])
                            verified_air.update((anchor, _above(anchor, 1)))
                        break
                    except Replan as exc:
                        raise DiamondStanceUnconfirmed(f"采钻前黎明出洞未完成：{exc}") from exc
                    if pit.get("kind") == MINE_SHELTER and not action.get("error_code"):
                        if action["op"] == "dig" and action.get("pos"):
                            verified_air.add(_cell(action["pos"]))
                        elif action["op"] == "move_to" and action.get("pos"):
                            tread = _cell(action["pos"])
                            verified_air.update((tread, _above(tread, 1)))
                    yield action
            card_hit("C-776", "白天封口坑内按普通矿井起步采钻")

        covered_work = self.covered_mining and is_night_shelter_window(status)
        if covered_work:
            trail_scope = state.world_scope()
            night_work = True
            cover = CoveredMining(ex, state, from_shelter=self.start_from_shelter, allow_deep_resume=True)
            prospect_epoch = cover.epoch
            lowest_y = cover.origin[1]
            shelter = cover.info
            if shelter is not None and shelter_mining_safety_pause(state, shelter):
                raise Replan("洞内开凿仍在等待安全状态稳定")
            prefix = _shelter_trail(state, state.st)[1] if shelter is not None else ()

            def remember_covered_trail(*, checkpoint=False):
                if shelter is None or not state.st.get("pos"):
                    return
                y = _cell(state.pos)[1]
                if y > DIAMOND_SHAFT_RESUME_Y or (checkpoint and y != DIAMOND_SHAFT_RESUME_Y):
                    return
                _, route, _ = _shelter_trail(state, state.st)
                _remember_sealed_diamond_descent(
                    ex, state, _world_memo(state), shelter, route, scope=trail_scope, epoch=cover.epoch,
                )

            def record_covered_landing():
                nonlocal lowest_y, stairs
                lowest_y = min(lowest_y, _cell(state.pos)[1])
                stairs += 1
                remember_covered_trail(checkpoint=True)
                radar.scan(ex, state, state.st)

            def clear_covered_pickup():
                if (here := diamond_trip_cell(state)) is None or here[1] > DIAMOND_SHAFT_RESUME_Y:
                    return
                _, route, _ = _shelter_trail(state, state.st)
                yield from _ensure_ore_space(
                    ex, state, "diamond", shaft_local=True, protected=map(_cell, route),
                    shaft=cover.origin,
                )

            try:
                radar.scan(ex, state, status)
                yield from within_budget(cover.prospect(
                    ores=DIAMOND_ORES, drop="diamond", target=goal_qty, allowed_picks=frozenset(_IRON_PICKS),
                    steps=140, min_y=_MIN_Y, on_landing=record_covered_landing,
                    before_pickup=clear_covered_pickup,
                ))
            finally:
                if len(cover.walked_stair) > 1:
                    route = [*map(_cell, prefix[:-1]), *cover.walked_stair] if prefix else cover.walked_stair
                    _remember_covered_diamond_descent(
                        ex, state, route, shelter=shelter, scope=trail_scope, epoch=cover.epoch,
                    )
            if state.count("diamond") < goal_qty:
                yield self._partial(initial, state.count("diamond"), goal_qty)
                raise EnvBlocked("覆盖矿道未采齐钻石", missing_predicate=COVERED_MINING_STAIR,
                                 searched_volume="覆盖矿道已确认矿面与阶梯", wake_on="cell_or_inventory_changed")
            return

        # Nearby loot is allowed in any observed dimension; descent remains Overworld-only.
        status = yield from ensure_stable_diamond_stance(
            ex, state, dimension=None, before_move=check_relocation, status=status,
        )
        check_budget()
        trail_scope = state.world_scope()
        night_work = is_night_shelter_window(status)
        if night_work and mine_shelter_at_stance(state, status) is not None:
            raise _SealAtNightfall("夜间开工站位已封口，切入封闭矿段作业")
        if night_work and not _diamond_night_enclosure(state, status):
            raise Replan("夜间采钻前未确认安全矿道或封口避难坑")
        shelter = shelter_at_stance(state, status) if night_work else None
        shelter_trail, continuation = (), False
        if shelter is not None:
            if not _excavatable_shelter(shelter):
                raise Replan("此类避难所没有可安全下探的封口岩壁")
            status, shelter = require_shelter_worksite(ex, state, excavating=True)
            if shelter_mining_safety_pause(state, shelter):
                raise Replan("洞内开凿仍在等待安全状态稳定")
        elif night_work:
            shelter, shelter_trail, continuation = _shelter_trail(state, status)
        elif _shelter_trail(state, status)[0] is not None:
            card_hit("C-778", "白天在旧避难矿道按正常矿道流程采钻")
        check_worksite(status)
        exit_reserve = (shelter or {}).get("exit_pick_uses") or 0
        try:
            if not night_work:
                yield from _nearby_loot(ex, state, {"diamond": goal_qty}, status)
        except Replan:
            looted = state.count("diamond")
            if initial < looted < goal_qty:
                yield self._partial(initial, looted, goal_qty)
            raise
        if state.count("diamond") >= goal_qty:
            return
        prospect_epoch = ex._preempt_epoch
        approached_shaft_tip = None
        rewalked_diamond_tread = False
        shallow_stalls = _SHALLOW_STALLS.get(vc) if vc is not None else None

        def shallow_chunk_cooling(entry):
            key = _shallow_chunk_key(trail_scope, entry)
            stall = shallow_stalls.get(key) if shallow_stalls else None
            if stall is None or not stall.cool_until:
                return False
            if stall.cool_until > monotonic():
                return True
            del shallow_stalls[key]
            return False

        try:
            # _safe_status settles dry airborne samples before accepting the stance.
            start = _safe_status(ex, state, "overworld")
            check_worksite(start)
            if _pick(_fresh_inventory(ex, state), _IRON_PICKS, 1) is None:
                if not (yield from self._repair_camp_pick(ex, state, start)):
                    raise Replan("开采暴露钻矿前请补有耐久的铁镐、钻石镐或下界合金镐")
                start = _safe_status(ex, state, "overworld")
                check_worksite(start)
            _, wear = _terrain_pick_stock(state)
            guided_ore = _low_wear_diamond_target(state, start, "overworld", wear, exit_reserve=exit_reserve)
            local_only = (guided_ore is None and wear < _PROSPECT_PICK_USES
                          and _can_work_local_diamonds(state, start, "overworld", wear))
            if guided_ore is None and not local_only:
                yield from within_budget(prepare_mine_water(ex, state, start), preserve_prospect=True)
            start_tread = _cell(start["pos"])
            resume = self._resume
            start_memo = _world_memo(state) if start_tread[1] <= DIAMOND_SHAFT_RESUME_Y else None
            start_shaft = start_memo.get_mine_shaft() if start_memo is not None else None
            yield from within_budget(_ensure_ore_space(
                ex, state, "diamond", shaft_local=start_tread[1] <= DIAMOND_SHAFT_RESUME_Y,
                protected=saved_shaft_route(start_shaft),
                shaft=_cell(start_shaft["entry"]) if start_shaft is not None else None,
                relocate_on_pickup=not (night_work or shelter is not None or local_only or guided_ore is not None),
            ), preserve_prospect=True)
            if _cell(state.pos) != _cell(start["pos"]):
                start = _safe_status(ex, state, "overworld")
                check_worksite(start)
            memo = _world_memo(state)
            existing_shaft = memo.get_mine_shaft(dimension="overworld") if memo is not None else None
            primary_route = saved_shaft_route(existing_shaft)
            dcamp = memo.get_diamond_camp(dimension="overworld") if memo is not None else None
            if dcamp is not None and route_ready(dcamp) and (
                    existing_shaft is None
                    or (_cell(existing_shaft["entry"]) == camp_route(dcamp)[0]
                        and existing_shaft["lowest_y"] > int(dcamp["depth"]))):
                restored = restore_camp_shaft(memo, dcamp, existing=existing_shaft)
                if restored is not None:
                    existing_shaft = restored
                    primary_route = saved_shaft_route(existing_shaft)
                    card_hit("C-1508", f"按钻石层营地来路复用旧井 Y={dcamp['depth']}，不在地表重开阶梯")
            start_cell = _cell(start["pos"])
            if (memo is not None and start_cell[1] >= 50 and resume is None
                    and not (dcamp is not None and route_ready(dcamp) and start_cell == camp_cell(dcamp))
                    and not (dcamp is not None and route_ready(dcamp) and existing_shaft is not None
                             and _cell(existing_shaft["entry"]) == camp_route(dcamp)[0])):
                picked = memo.select_mine_shaft(start["pos"], dimension="overworld")
                if picked is not None and (
                        existing_shaft is None
                        or _cell(picked["entry"]) != _cell(existing_shaft["entry"])):
                    # Reuse the nearest deep walked shaft instead of cutting a fresh one from the surface.
                    picked.setdefault("heading", [1, 0])
                    picked.setdefault("branch_index", {})
                    existing_shaft = picked
                    primary_route = saved_shaft_route(existing_shaft)
                    card_hit("C-1509", f"从矿道网选最深 Y={picked['lowest_y']} 的旧井复用，不在地表另开新井")
            surface_retry = start_cell[1] >= 50 and state.count("diamond") == initial
            deep_shaft = existing_shaft is not None and existing_shaft["lowest_y"] <= DIAMOND_SHAFT_RESUME_Y
            camp = (memo.get_camp(dimension="overworld")
                    if memo is not None and (existing_shaft is None or surface_retry) else None)
            camp_entry = _cell(camp_pos) if (camp_pos := (camp or {}).get("mine_entry")) is not None else None
            entry_pos = _cell(existing_shaft["entry"]) if existing_shaft is not None else None
            camp_mouth = camp_entry is not None and (entry_pos is None or camp_entry == entry_pos)
            approach_radius = (DIAMOND_SHAFT_RETURN_RADIUS if surface_retry and (deep_shaft or camp_mouth)
                               else _SHAFT_APPROACH_RADIUS)
            if primary_route:
                approach_shaft = start_cell != primary_route[-1] and (
                    start_cell in primary_route
                    or (start_cell[1] > primary_route[-1][1] and math.dist(start_cell, entry_pos) <= approach_radius)
                )
            elif existing_shaft is not None and not (
                camp_mouth and _cell(existing_shaft["lowest_pos"]) == entry_pos
            ):
                approach_shaft = (
                    start_cell[1] > existing_shaft["lowest_y"] + 2
                    and (math.dist(start_cell, entry_pos) <= approach_radius
                         or (not surface_retry
                             and math.dist(start_cell, existing_shaft["lowest_pos"]) <= approach_radius))
                )
            else:
                # Resolving the camp mouth can create an entry-only record before navigation finishes.
                if entry_pos is None and camp_mouth:
                    entry_pos = camp_entry
                approach_shaft = (entry_pos is not None and 3.0 < math.dist(start_cell, entry_pos) <= approach_radius
                                  and start_cell[1] >= entry_pos[1] - 2)
            bypass_shaft = entry_pos is not None and shaft_entry_cooling(state, entry_pos, dimension="overworld")
            if entry_pos is not None and not (bypass_shaft or deep_shaft) and shallow_chunk_cooling(entry_pos):
                bypass_shaft = True
                card_hit("C-1294", "跳过位于浅井冷却区块的已登记井口")
            shaft_route = shaft_waypoints(state, existing_shaft, target_y=_MIN_Y) if existing_shaft else ()
            shaft_anchors = {*shaft_route, _cell(existing_shaft["lowest_pos"])} if existing_shaft else set()
            saved_face = (existing_shaft or {}).get("diamond_face", ())
            if existing_shaft:
                shaft_anchors.update(map(_cell, existing_shaft.get("diamond_spine", ())))
                shaft_anchors.update(map(_cell, saved_face))
            interrupted_here = resume is not None and start_cell == resume.tread
            interrupted_shaft = bool(resume is not None and resume.entry == entry_pos and existing_shaft
                                     and (interrupted_here or not bypass_shaft))
            if interrupted_here:
                approach_shaft = False
                card_hit("C-1343", f"原 C-1330：从已核验的旧井断点 Y={start_cell[1]} 继续采钻")
            resume_workings = bool(shaft_anchors and start_cell[1] <= _MIN_Y
                                   and _in_primary_workings(state, start_cell, shaft_anchors))
            resume_shallow = bool(not night_work and (interrupted_here or (
                not bypass_shaft and existing_shaft and start_cell == _cell(existing_shaft["lowest_pos"])))
                and start_cell[1] > _MIN_Y)
            redirect_route = recorded_workings(state, start["pos"]) if self.shaft_redirect and shelter is None else ()
            if (bypass_shaft and redirect_route and redirect_route[0] == entry_pos
                    and existing_shaft is not None and existing_shaft["lowest_y"] > _DIAMOND_MAX_GEN_Y):
                redirect_route = ()
                card_hit("C-896", "已冷却的浅井不接受原井换向提示")
            if redirect_route and not night_work and start_cell[1] > _MIN_Y:
                resume_shallow = True
            resume_workings = resume_workings or resume_shallow or bool(redirect_route)
            if (dcamp is not None and shelter is None and route_ready(dcamp)
                    and start_cell == camp_cell(dcamp)):
                # Already standing on the recorded camp tread: work here, never reopen a surface stair.
                resume_workings = True
                approach_shaft = False
                card_hit("C-1508", f"下一次采钻从钻石层营地 Y={dcamp['depth']} 起工，不从地表重下")
            if shelter is not None:
                # Neither branch accounting nor descent may share a sealed fallback's workings.
                approach_shaft, bypass_shaft = False, True
                resume_workings = False
                resume_shallow = False
            elif resume_workings:
                approach_shaft = bypass_shaft = False
            elif bypass_shaft:
                if approach_shaft:
                    card_hit("C-375", "跳过冷却中的井口，在当前站位探钻")
                card_hit("C-463", "探钻绕开台账冷却中的旧井口")
            if shelter is None and not resume_workings:
                if night_work:
                    approach_shaft = approach_shaft and start_cell in shaft_route[1:]
                    bypass_shaft = bypass_shaft or not (approach_shaft or start_cell in shaft_anchors)
                elif existing_shaft is not None and not approach_shaft and start_cell not in shaft_anchors:
                    bypass_shaft = True
            failed_entry = None
            alternate_camp = (
                surface_retry and not (night_work or shelter is not None or resume_workings or local_only)
                and (not approach_shaft or bypass_shaft) and camp_entry is not None and camp_entry != entry_pos
                and start_cell[1] >= camp_entry[1] - 2
                and 3.0 < math.dist(start_cell, camp_entry) <= DIAMOND_SHAFT_RETURN_RADIUS
                and not shallow_chunk_cooling(camp_entry)
                and not shaft_entry_cooling(state, camp_entry, dimension="overworld")
            )

            if guided_ore is not None:
                approach_shaft = alternate_camp = False
                card_hit("C-1287", f"铁级镐余 {wear} 次，按石级以上耐久直取保留钻矿 {guided_ore}")
            if not (night_work or local_only or interrupted_here) and memo is not None:
                nearby_ore, retry_route = _known_diamond_approach(state, memo, start, shaft_route, target=guided_ore)
                if (not interrupted_shaft and (approach_shaft or alternate_camp) and nearby_ore is not None
                        and _dry_name(mining_block(ex, nearby_ore, force=True)) in DIAMOND_ORES):
                    approach_shaft = alternate_camp = False
                    card_hit("C-787", "已在保留钻矿旁，不继续下到旧井底")
                elif retry_route is not None and (not interrupted_shaft or retry_route == (resume.entry, resume.tread)):
                    resumed = yield from within_budget(resume_iron_mine_trail(
                        ex, state, start, excluded=(), flooded_chunks=(), exhausted_shafts=(), shaft=retry_route,
                    ), preserve_prospect=True)
                    if resumed is not None:
                        start = _safe_status(ex, state, "overworld")
                        check_worksite(start)
                        approach_shaft = alternate_camp = False
                        here = _cell(start["pos"])
                        resume_shallow = (not night_work and not bypass_shaft and existing_shaft is not None
                                          and here[1] > _MIN_Y and here == _cell(existing_shaft["lowest_pos"]))
                        resume_workings = resume_shallow or (
                            here[1] <= _MIN_Y and _in_primary_workings(state, here, shaft_anchors)
                        )
                        card_hit("C-787", "沿旧干燥矿梯返回保留的钻矿")
            shaft_retry = False
            if (approach_shaft and deep_shaft and not (bypass_shaft or local_only or night_work)
                    and start_cell not in shaft_route and start_cell[1] < entry_pos[1]
                    and (tread := nearby_shaft_tread(start_cell, shaft_route)) is not None):
                if (yield from within_budget(walk_dry_ore_route(
                    ex, state, tread, max_radius=SHAFT_TREAD_JOIN_RADIUS,
                ), preserve_prospect=True)):
                    start = _safe_status(ex, state, "overworld")
                    card_hit("C-968", "地下通过同层干路接回主井，不绕行地表井口")
                else:
                    shaft_retry = bypass_shaft = True
                    approach_shaft = False
            if alternate_camp:
                card_hit("C-867", "主井当前不可回返，转向已登记营地矿口")
                try:
                    yield from within_budget(navigate_to_shaft(
                        ex, state, target_y=DIAMOND_LAYER_Y, dimension="overworld",
                        max_dist=DIAMOND_SHAFT_RETURN_RADIUS, alternate_entry=camp_entry,
                        before_descent=prepare_mine_water,
                    ), preserve_prospect=True)
                except NavRouteBlocked:
                    failed_entry = camp_entry
                else:
                    start = _safe_status(ex, state, "overworld")
                    check_worksite(start)
                bypass_shaft = True
            elif approach_shaft and not (bypass_shaft or local_only):
                if (existing_shaft is not None and continuing_dry_descent(state, start_cell, other_than=entry_pos)
                        and shaft_entry_recently_blocked(state, entry_pos, dimension="overworld")):
                    card_hit("C-463", "旧井可重试，但继续已确认的备用干阶")
                else:
                    if not same_prospect():
                        raise Replan("探钻前角色状态变化或安全抢占")
                    if approach_radius > _SHAFT_APPROACH_RADIUS and (
                        _SHAFT_APPROACH_RADIUS < math.dist(start_cell, entry_pos) <= approach_radius
                    ):
                        card_hit("C-867", "从地表远距回返已登记深井或营地矿口")
                    try:
                        approached_shaft = yield from within_budget(navigate_to_shaft(
                            ex, state, target_y=resume.tread[1] if interrupted_shaft and resume.tread in primary_route
                            else DIAMOND_LAYER_Y, dimension="overworld", max_dist=approach_radius,
                            before_descent=prepare_mine_water,
                        ))
                    except NavRouteBlocked:
                        bypass_shaft, failed_entry = True, entry_pos
                        alternate = (memo.select_mine_shaft(start["pos"], dimension="overworld")
                                     if memo is not None else None)
                        alt_entry = _cell(alternate["entry"]) if alternate is not None else None
                        if alternate is not None and alt_entry != entry_pos:
                            # Surface route to the primary is blocked; descend another walked shaft.
                            card_hit("C-1509", f"井口路线受阻，改从矿道网另一条旧井 Y={alternate['lowest_y']} 下行")
                            alternate.setdefault("heading", [1, 0])
                            alternate.setdefault("branch_index", {})
                            memo.set_mine_shaft(
                                alt_entry, dimension="overworld", lowest_y=alternate["lowest_y"],
                                lowest_pos=alternate["lowest_pos"], heading=alternate["heading"],
                                route=alternate.get("route", ()), promote=True,
                            )
                            try:
                                approached_shaft = yield from within_budget(navigate_to_shaft(
                                    ex, state, target_y=DIAMOND_LAYER_Y, dimension="overworld",
                                    max_dist=DIAMOND_SHAFT_RETURN_RADIUS,
                                    before_descent=prepare_mine_water,
                                ))
                            except NavRouteBlocked:
                                pass
                            else:
                                existing_shaft = approached_shaft
                                entry_pos = alt_entry
                                primary_route = saved_shaft_route(existing_shaft)
                                start = _safe_status(ex, state, "overworld")
                                check_worksite(start)
                                start_cell = _cell(start["pos"])
                                here = start_cell
                                resume_shallow = here[1] > _MIN_Y and here == _cell(existing_shaft["lowest_pos"])
                                resume_workings = resume_shallow or (
                                    here[1] <= _MIN_Y and _in_primary_workings(state, here, {*primary_route})
                                )
                                bypass_shaft = False
                                card_hit("C-1509", f"已沿矿道网另一条旧井抵达 Y={here[1]}")
                    else:
                        existing_shaft = approached_shaft
                        primary_route = saved_shaft_route(existing_shaft)
                        saved_face = (existing_shaft or {}).get("diamond_face", ())
                        start = _safe_status(ex, state, "overworld")
                        check_worksite(start)
                        here = _cell(start["pos"])
                        if (interrupted_shaft and existing_shaft is not None
                                and here == _cell(existing_shaft["lowest_pos"]) and saved_face):
                            spine = primary_diamond_spine(existing_shaft)
                            face = [*spine, *map(_cell, saved_face[1:])] if spine else []
                            if resume.tread in face and here in face and face.index(here) < face.index(resume.tread):
                                segment = face[face.index(here):face.index(resume.tread) + 1]
                                yield from within_budget(walk_spine_rejoin(
                                    ex, state, segment, scope=trail_scope, epoch=prospect_epoch,
                                ), preserve_prospect=True)
                                start = _safe_status(ex, state, "overworld")
                                check_worksite(start)
                                here = _cell(start["pos"])
                                card_hit("C-1343", f"原 C-1330：核验旧支道后续挖危险中断处 {here}")
                        if existing_shaft is not None and here != start_cell and here == _cell(existing_shaft["lowest_pos"]):
                            approached_shaft_tip = here
                        elif (_DEEP_BRANCH_Y < here[1] <= _DIAMOND_MAX_GEN_Y and here[1] < start_cell[1]
                              and here in primary_route):
                            # Navigation may settle on a verified tread just before an obstructed anchor.
                            rewalked_diamond_tread = True
                        resume_shallow = (not night_work and existing_shaft is not None and here[1] > _MIN_Y
                                          and here == _cell(existing_shaft["lowest_pos"]))
                        if resume_shallow or (here[1] <= _MIN_Y and here in shaft_anchors):
                            resume_workings = True
                        if interrupted_shaft and here in primary_route and here != start_cell:
                            card_hit("C-1343", f"原 C-1330：复核原井干阶，回到 Y={here[1]} 续挖")
        except Replan:
            collected = state.count("diamond")
            if initial < collected < goal_qty:
                yield self._partial(initial, collected, goal_qty)
            raise
        path = [_cell(start["pos"])]
        night_shaft = night_work and shelter is None
        if night_shaft:
            verified_air.update(_connected_shaft_air(state, path[0], shaft_anchors.union(primary_route)))
        mark_shaft_air = bool(verified_air)
        start_y = lowest_y = path[0][1]
        started_with_two_iron = start_y > DEEP_DESCENT_TARGET_Y and state.count("iron_pickaxe") >= 2
        descent_depth = max(0, start_y - _MIN_Y)
        waypoints = [start["pos"]]
        surface_checked = surface_entry = track_primary = False
        tried_ores = set()
        ore_steps: dict[Cell, int] = {}
        ore_revisits: dict[Cell, set[tuple[Cell, Cell]]] = {}
        cave_approached: set[Cell] = set()
        mined_ores = set()
        skipped_high_scan = False
        surveyed_bonus = False
        mined_lapis = False
        lapis_scan_cell = None
        mined_redstone = 0
        redstone_scan_cells: set[Cell] = set()
        descent_stopped = False
        blocked_descent_origins: set[Cell] = set()
        shallow_stopped = False
        dig_sync_stall = False
        descent_reasons = {}
        descent_reason_origin: Cell | None = None
        visited_bridge_levels: set[int] = set()
        hollow_detours = 0
        fork_shelter = None
        branch_progress = BranchProgress()
        branch_resync_stances: set[Cell] = set()
        branch_intermediate: list[Cell] = []
        branches_done = 0
        deep_branch_cuts = 0
        last_branch_progress = False
        branch_level = branch_heading = None
        tried_upper_fishbone = False
        blocked_diamond_tip = None
        branched = False
        marked_group = 0
        mark_extended_branch = False
        mark_diamond_branch = resume_workings or night_work
        branch_hits = []
        reported_branch_hits: set[tuple[Cell, Cell]] = set()
        lava_stance = None
        lava_sources = ()
        visited_columns = {(path[0][0], path[0][2])}
        if resume_shallow:
            visited_columns.update((x, z) for x, _, z in shaft_route)
        visited_columns.update((x, z) for x, _, z in redirect_route)
        shelter_columns = _shelter_columns(shelter) if shelter is not None else set()
        shelter_columns.update((x, z) for x, _, z in map(_cell, shelter_trail))
        visited_columns.update(shelter_columns)
        saved_heading = (
            tuple(existing_shaft["heading"])
            if (not bypass_shaft and existing_shaft is not None and tuple(existing_shaft["heading"]) in CARDINALS)
            else None
        )
        heading = saved_heading or CARDINALS[0]
        if resume is not None and resume.heading in CARDINALS and path[0] == resume.tread:
            heading = resume.heading
        elif saved_heading is None and shelter is None and not night_work:
            bearing, remembered = _memo_descent_heading(memo, path[0])
            if bearing is not None:
                heading = bearing
                card_hit("C-1551", f"新井按已见钻矿 {remembered[1]}（横距 {remembered[0]:.0f}m）定向 "
                                   f"{bearing}，默认 {CARDINALS[0]}")

        def ensure_pickup_space(item, *, optional=False):
            here = _cell(state.pos)
            return _ensure_ore_space(
                ex, state, item, optional=optional, shaft_local=here[1] <= DIAMOND_SHAFT_RESUME_Y,
                protected=chain(path, primary_route), shaft=_cell(existing_shaft["entry"]) if existing_shaft else path[0],
            )
        redirect = self.shaft_redirect if redirect_route else 0
        entered_redirected = bool(redirect)
        reach_mod = _reach_mod()

        def remember_trail(*, checkpoint=False):
            nonlocal existing_shaft, primary_route, track_primary
            if shelter is not None:
                route = dry_waypoints
                if len(route) < 2 or route[-1][1] > DIAMOND_SHAFT_RESUME_Y:
                    return
                if _cell(route[0]) != _cell(shelter["pos"]):
                    if not shelter_trail or _cell(shelter_trail[-1]) != _cell(route[0]):
                        return
                    route = [*shelter_trail[:-1], *route]
                remembered = _remember_sealed_diamond_descent(
                    ex, state, memo, shelter, route, scope=trail_scope, epoch=prospect_epoch,
                )
            elif fork_shelter is not None:
                remembered = _remember_sealed_diamond_descent(
                    ex, state, memo, fork_shelter, dry_waypoints, scope=trail_scope, epoch=prospect_epoch,
                )
            else:
                remembered = remember_shaft_descent(
                    ex, state, dry_waypoints, scope=trail_scope, epoch=prospect_epoch, surface_entry=surface_entry,
                    checkpoint=checkpoint, bypassed_entry=entry_pos if bypass_shaft and not alternate_camp else None,
                    extend=resume_shallow,
                ) is not None
            if remembered:
                track_primary = True
                if memo is not None:
                    existing_shaft = memo.get_mine_shaft(dimension="overworld")
                    primary_route = saved_shaft_route(existing_shaft)

        def remember_shallow_tip():
            if len(dry_waypoints) < 2 or not same_prospect():
                return
            record_mine_trail(state, dry_waypoints, scope=trail_scope, extend=True, allow_level=True)
            if memo is None or not track_primary or bypass_shaft or existing_shaft is None:
                return
            extension = list(map(_cell, dry_waypoints))
            entry = _cell(existing_shaft["entry"])
            base = primary_route or shaft_waypoints(state, existing_shaft, target_y=_MIN_Y)
            if extension[0] in base:
                extension[:0] = base[:base.index(extension[0])]
            tip = extension[-1]
            if (extension[0] == entry and tip[1] <= existing_shaft["lowest_y"] and extension != primary_route
                    and len(set(extension)) == len(extension)
                    and all(_stair_edge(a, b) for a, b in zip(extension, extension[1:]))):
                # The shared deep checkpoint only replaces strictly lower tips.
                memo.set_mine_shaft(entry, dimension="overworld", lowest_pos=tip, heading=heading,
                                    branch_index=existing_shaft["branch_index"], route=extension)

        def align_descent(point, origin, *, before_cut=False):
            nonlocal surface_checked, surface_entry, track_primary, start_y, lowest_y, descent_depth
            if not dry_waypoints:
                # Only the first freshly confirmed landing after approach anchors either trail.
                if origin != path[0]:
                    path[0] = origin
                    visited_columns.clear()
                    visited_columns.update(shelter_columns)
                    visited_columns.add((origin[0], origin[2]))
                    start_y = lowest_y = origin[1]
                    descent_depth = max(0, start_y - _MIN_Y)
                    card_hit("C-463", "探钻以实际落脚点校正起点")
                waypoints[0] = point
                dry_waypoints.append(point)
                if not bypass_shaft and existing_shaft is not None:
                    track_primary = origin == _cell(existing_shaft["lowest_pos"]) or origin in primary_route
                    if not track_primary and not primary_route:
                        route = shaft_waypoints(state, existing_shaft, target_y=DIAMOND_LAYER_Y)
                        for i, cell in enumerate(route):
                            # Legacy return trails can contain side trips, not just dry staircase steps.
                            if i and not _stair_edge(route[i - 1], cell):
                                break
                            if origin == cell:
                                track_primary = True
                                break
            elif origin != _cell(dry_waypoints[-1]):
                remember_trail()
                for i in range(len(dry_waypoints) - 2, -1, -1):
                    if origin == _cell(dry_waypoints[i]):
                        del dry_waypoints[i + 1:]
                        return
                dry_waypoints[:] = [point]
                surface_checked = surface_entry = track_primary = False
            if before_cut and shelter is None and len(dry_waypoints) == 1 and not surface_checked:
                # Classify the entrance from the confirmed dry stance immediately before the first cut.
                surface_checked = True
                surface_entry = (
                    (not track_primary or origin == _cell(existing_shaft["entry"]))
                    and has_open_mine_ceiling(ex, point)
                )
                if surface_entry:
                    card_hit("C-463", "确认干燥露天落脚后保留地表井口")

        def prospect_lava(status, *, changed=False):
            nonlocal lava_stance, lava_sources
            cell = _cell(status["pos"])
            if changed or cell != lava_stance:
                lava_sources = mine_lava_sources(ex, state, status)
                lava_stance = cell
            return lava_sources

        def fill_prospect_lava(status=None):
            if status is None:
                status = _safe_status(ex, state, "overworld")
                check_worksite(status)
            sources = prospect_lava(status)
            if check_budget(optional=True):
                yield from _use_prospect_lava(ex, state, status, sources)

        def record_advance(pos, *, hollow_detour=False):
            nonlocal existing_shaft, heading, track_primary, lowest_y
            previous = path[-1]
            cell = _cell(pos)
            path.append(cell)
            lowest_y = min(lowest_y, cell[1])
            waypoints.append(pos)
            connected_step = _stair_edge(previous, cell)
            if connected_step and cell[1] == previous[1]:
                # A horizontal detour may return to a previous landing, not extend the trail.
                for point in reversed(dry_waypoints):
                    landing = _cell(point)
                    if landing[1] != previous[1]:
                        break
                    if landing == cell:
                        connected_step = False
                        break
            if connected_step:
                dry_waypoints.append(pos)
            else:
                align_descent(pos, cell)
            visited_columns.add((cell[0], cell[2]))
            heading = self._normalize_heading(cell[0] - previous[0], cell[2] - previous[2], heading)
            if (memo is not None and connected_step and fork_shelter is None
                    and not bypass_shaft and not primary_route and same_prospect()):
                if existing_shaft is None:
                    existing_shaft = memo.set_mine_shaft(
                        _cell(dry_waypoints[0]), dimension="overworld",
                        lowest_y=cell[1], lowest_pos=cell, heading=heading,
                    )
                    track_primary = True
                elif track_primary:
                    if hollow_detour and _cell(existing_shaft["lowest_pos"]) == previous:
                        # update_mine_shaft only replaces lowest_pos on a strictly lower Y.
                        existing_shaft = memo.set_mine_shaft(
                            existing_shaft["entry"], dimension="overworld", lowest_y=cell[1],
                            lowest_pos=cell, heading=heading, branch_index=existing_shaft["branch_index"],
                        )
                    else:
                        existing_shaft = memo.update_mine_shaft(
                            dimension="overworld", lowest_y=cell[1], lowest_pos=cell, heading=heading,
                        )
            if connected_step and cell[1] <= DEEP_SHAFT_MAX_Y and (
                len(dry_waypoints) == 2
                or cell[1] in (DEEP_SHAFT_MAX_Y, _cell(dry_waypoints[0])[1] - DEEP_SHAFT_MIN_DROP)
                or (shelter is not None and cell[1] == DIAMOND_SHAFT_RESUME_Y)
            ):
                remember_trail(checkpoint=True)
            self._active_trip(state).observe(
                state, cell, waypoints=dry_waypoints, heading=heading, surface_route=surface_entry,
            )

        def observe_branch_stance():
            nonlocal deadline, deep_cut_cells
            status = _safe_status(ex, state, "overworld")
            check_worksite(status)
            cell = _cell(status["pos"])
            if deep_spine and branch_progress.cut_cells > deep_cut_cells:
                deep_cut_cells = branch_progress.cut_cells
                # Confirmed new cuts count as progress even through a barren interval.
                # Walking existing tunnels or retrying the same ore does not prolong the run.
                deadline = monotonic() + _PROSPECT_BUDGET_S
            for tread in branch_intermediate:
                record_branch_stance(tread, _center(tread))
            branch_intermediate.clear()
            record_branch_stance(cell, status["pos"])

        def record_intermediate_branch_landing(_source, cell):
            # A checked bulk walk reports every traversed edge but observes only the end.
            if cell != _cell(state.pos):
                branch_intermediate.append(cell)

        def record_branch_stance(cell, pos):
            nonlocal branched, marked_group, mark_extended_branch, mark_diamond_branch
            if cell != path[-1]:
                if cell in path:
                    # A rib return rejoins the verified route; don't retain a loop.
                    del path[path.index(cell) + 1:]
                    while _cell(waypoints[-1]) != cell:
                        waypoints.pop()
                else:
                    path.append(cell)
                    waypoints.append(pos)
                    visited_columns.add((cell[0], cell[2]))
                    branched = True
                    group = branches_done + 1
                    if group != marked_group and (branch_level == cell[1] or cell[1] > _DEEP_BRANCH_Y):
                        card_hit("C-589", f"第 {group} 组鱼骨确认干燥落脚，Y={cell[1]}")
                        marked_group = group
                    if mark_diamond_branch:
                        card_hit("C-475", f"确认沿 Y={cell[1]} 鱼骨续挖落脚，目标钻石库存 {goal_qty}")
                        mark_diamond_branch = False
                    if mark_extended_branch:
                        card_hit("C-324", "扩大支道开凿轮数或层位后确认新的落脚点")
                        mark_extended_branch = False

        def ore_preserved(ore, origin):
            return ((ore[0], ore[2]) in shelter_columns
                    or ore == radar_target
                    or ore in wall_deferred
                    or (night_work and column_touches_natural_cave(
                        ex, (ore,), prev_cell=origin, known_air=known_work_air(),
                    )))

        def sweep_side(origin, protected=(), blocks=None, *, previous_tread=None, dig_guard=None):
            def side_budget(_):
                away = _cell(state.pos) != origin
                if not check_budget(optional=away) or state.count("diamond") >= goal_qty:
                    return False
                check_worksite()
                if not same_prospect():
                    raise Replan("顺采伴生矿前角色状态变化或安全抢占")
                if not away and origin[1] <= DIAMOND_SHAFT_RESUME_Y and empty_slot_count(state) in (0, 1):
                    yield from ensure_pickup_space("raw_iron", optional=True)
                    check_worksite()

                return True

            if blocks is None:
                observed = scan_blocks(ex, state, (*DESCENT_SIDE_ORES, *DIAMOND_ORES, *STRONGHOLD_SCAN_BLOCKS),
                                       radius=5, limit=24, verify=False)
                if bare(observed["dimension"]) != "overworld":
                    raise Replan("阶梯扫矿期间切换维度")
                blocks = observed["blocks"]
                _record_descent_diamonds(memo, blocks)
            floors_and_stairs = {_above(cell, dy) for cell in path for dy in (-1, 0, 1, 2)}
            excluded = floors_and_stairs.union(protected)
            iron_before = state.count("raw_iron")
            mined = yield from sweep_descent_side_ores(
                ex, state, origin=origin, protected=excluded,
                target_ores=DIAMOND_ORES, eligible_ores=_DESCENT_NON_REDSTONE_ORES,
                allowed_picks=STONE_OR_BETTER_PICKS,
                blocks=blocks, min_high_uses=max(15, exit_reserve), before_dig=side_budget,
                previous_tread=previous_tread,
                skip_ore=lambda cell: ore_preserved(cell, origin),
                dig_guard=dig_guard,
                approach_ores=DIAMOND_ORES,
            )
            if origin[1] <= DIAMOND_SHAFT_RESUME_Y and (iron := state.count("raw_iron") - iron_before) > 0:
                card_hit("C-1343", f"原 C-1330：井下顺采粗铁实收 {iron}，复用矿点耗尽与背包记账")
            check_budget()
            # A side dig can end one tread back; let the caller rejoin the landing first.
            if _cell(state.pos) == origin:
                mined += yield from sweep_redstone(origin, blocks=blocks, tried=excluded, dig_guard=dig_guard)
            return mined

        def guard_ore_wear(ore, *, origin=None):
            _fresh_inventory(ex, state)
            _, wear = _terrain_pick_stock(state)
            need = max(_ORE_PICK_RESERVE, _ore_wear_needed(origin, ore)) if origin is not None else _ORE_PICK_RESERVE
            required = need + exit_reserve
            if wear >= required:
                return
            # Keep iron-tier wear for the ore. Each actual cut still budgets its own tool.
            total = _exit_pick_stock(state)
            if wear >= _ORE_PICK_RESERVE and total >= required:
                card_hit("C-1212", f"普通开凿和出口按总耐久 {total} 预算，保留铁级耐久 {wear} 继续近接")
                return
            if memo is not None:
                memo.record_seen(_KNOWN_DIAMOND, "diamond_ore", ore, dimension="overworld",
                                 tag=f"{_DIAMOND_WEAR_TAG}{required}")
            card_hit("C-787", f"近接及出口需要 {required} 耐久，现有总耐久 {total}、铁级 {wear}，保留矿点")
            raise MiningToolUnavailable("近接开凿须保留采钻及原出口的镐耐久，请补镐")

        def guard_night_cut(cell):
            check_worksite(_safe_status(ex, state, "overworld"))
            if (cell[0], cell[2]) in shelter_columns:
                raise Replan("禁止开凿避难坑封口、工作站或原出口")
            _fresh_inventory(ex, state)
            _, wear = _terrain_pick_stock(state)
            if wear < 2 or _exit_pick_stock(state) <= exit_reserve:
                raise MiningToolUnavailable("开凿须保留采钻和原出口的镐耐久")
            if wear <= exit_reserve:
                card_hit("C-802", "单格开凿按石级以上总耐久保留出口")
            yield from ()

        def guard_enclosed_cut(cell):
            yield from guard_night_cut(cell)
            current = _cell(state.pos)
            x, _, z = cell
            cuts = ((x, current[1], z), (x, current[1] + 1, z))
            if column_touches_natural_cave(ex, cuts, prev_cell=current, known_air=known_work_air()):
                raise MineStepUnsafe("cut", "开凿目标邻接未核验矿洞")

        def check_night_action(status, _target):
            check_worksite(status)

        before_action = check_night_action if night_shaft else None

        def guard_day_patch(status):
            check_budget()
            check_worksite(status)
            if not same_prospect():
                raise Replan("下探补洞期间角色状态变化或安全抢占")
            return not night_work and not is_night_shelter_window(status)

        def down_step(
            origin, heading, *, recover_water=True, mark_water_recovery=False, ore_hint=None, directions=None,
        ):
            nonlocal descent_reason_origin, mark_shaft_air
            if origin in blocked_descent_origins:
                card_hit("C-1373", "保留同层续挖，跳过当前站位已否决的四向下阶")
                return None
            guarded_night = night_work

            def guard_fluid_patch(status, target):
                check_budget()
                check_worksite(status)
                if not same_prospect():
                    raise Replan("下探封堵期间角色状态变化或安全抢占")
                return guarded_night == night_work and (target[0], target[2]) not in shelter_columns

            check_action = before_action
            if ore_hint is not None:
                guard_ore_wear(ore_hint, origin=None if ore_hint == radar_target else origin)

                def check_action(status, cell):
                    check_worksite(status)
                    if cell is not None:
                        guard_ore_wear(ore_hint)

            descent_reasons.clear()
            descent_reason_origin = origin
            patch_allowed = shelter is None and not night_work and origin[1] > -54
            patch_air = ({_above(cell, dy) for cell in chain(path, shaft_route if resume_shallow else ())
                          for dy in (0, 1, 2)} if patch_allowed else None)
            step = yield from self._down_step(
                ex, state, origin, path, visited_columns, heading, prospect_lava,
                exit_reserve=exit_reserve if night_work else None,
                before_dig=guard_night_cut if night_work else None,
                before_action=check_action, ore_preserved=ore_preserved if night_work or radar_target else None,
                known_air=known_work_air() if night_work else None,
                allow_cave_fallback=night_shaft, recover_water=recover_water, ore_hint=ore_hint,
                reasons=descent_reasons, patch_guard=guard_day_patch if patch_allowed else None,
                patch_air=patch_air, fluid_guard=guard_fluid_patch,
                directions=directions, mark_water_recovery=mark_water_recovery,
            )
            if (step is None and len(descent_reasons) == len(CARDINALS)
                    and _cell(_safe_status(ex, state, "overworld")["pos"]) == origin):
                blocked_descent_origins.add(origin)
            if step and _cell(step)[1] < origin[1] and mark_shaft_air:
                card_hit("C-585", "夜间复用已知矿道净空后确认下阶落脚")
                mark_shaft_air = False
            return step

        def sweep_lapis(cell):
            nonlocal mined_lapis, lapis_scan_cell
            if (night_work or cell[1] > 0 or mined_lapis or state.count("lapis_lazuli") >= 3
                    or cell == lapis_scan_cell):
                return
            lapis_scan_cell = cell
            before = state.count("lapis_lazuli")
            collected = yield from within_budget(collect_bonus_ores(
                ex, state, protected=path, max_blocks=0, keep_last_pick=True,
            ))
            mined_lapis = bool(collected) and state.count("lapis_lazuli") > before

        def sweep_redstone(cell, *, blocks=None, tried=None, dig_guard=None):
            nonlocal mined_redstone
            # C-1532: an enclosed mine tread is dry, roofed ground at any hour; a redstone face
            # beside the descent/branch is exactly the cheap Y<=15 stock the side goals need.
            enclosed = (night_work and shelter is not None and shelter.get("kind") == MINE_SHELTER
                        and state.is_in_sealed_shelter())
            if ((night_work and not enclosed) or cell[1] > _REDSTONE_MAX_Y
                    or (dig_guard is None and cell in redstone_scan_cells)
                    or mined_redstone >= _REDSTONE_QUOTA_BLOCKS or state.count("redstone") >= _REDSTONE_TARGET
                    or _terrain_pick_stock(state)[1] <= _PROSPECT_PICK_USES):
                return 0
            if dig_guard is None:
                redstone_scan_cells.add(cell)
            observed = None if blocks is None else {"blocks": [
                block for block in blocks if bare(block.get("name")) in REDSTONE_ORES
            ]}
            mined = (yield from within_budget(collect_bonus_ores(
                ex, state, protected=path, tried=tried, observed=observed, max_blocks=0,
                lapis_quota=False, redstone_quota=True, redstone_limit=_REDSTONE_QUOTA_BLOCKS - mined_redstone,
                keep_last_pick=True, dig_guard=dig_guard, night_enclosed=enclosed,
            ), optional=True, preserve_prospect=True)) or 0
            if mined and enclosed:
                card_hit("C-1532", f"封口矿道下探/支道旁顺手采红石 {mined} 块，库存 {state.count('redstone')}")
            mined_redstone += mined
            return mined

        def prepare_branch_picks(cuts):
            if (cuts[0][0], cuts[0][2]) in shelter_columns:
                return None
            snapshot = section_mining_blocks(ex, cuts, force=True)
            names = [_dry_name(mining_block(ex, cell, force=True, snapshot=snapshot)) for cell in cuts]
            if any(name in DIAMOND_ORES for name in names):
                return None  # Never use a corridor cut to destroy an unharvestable target.
            try:
                return (yield from _terrain_picks(ex, state, names, path=path, cuts=cuts,
                                                 exit_reserve=exit_reserve if night_work else None))
            except MiningToolUnavailable:
                if deep_spine:
                    card_hit("C-968", "深层鱼骨保留最后的铁级镐耐久，停工补镐")
                raise

        def check_ore_action(status, origin):
            check_worksite(status)
            if not same_prospect() or _cell(status["pos"]) != origin:
                raise Replan("钻矿近接期间站位变化或安全抢占")
            if status.get("on_ground") is not True or _stance_hazard(status):
                raise DiamondStanceUnconfirmed("钻矿近接期间未确认干燥落脚")

        def clear_ore_view(origin, ore):
            def protected(cell):
                cell = tuple(cell)
                return ((cell[0], cell[2]) in visited_columns
                        or not _safe_side_cut(ex, origin, cell, path, materials=_DETOUR_ROCK)
                        or (night_work and column_touches_natural_cave(
                            ex, (cell,), prev_cell=origin, known_air=known_work_air(),
                        )))

            def check_stance(status):
                check_ore_action(status, origin)
                if night_work and not enclosed_ore_stance(origin):
                    raise Replan("夜间清理钻矿视线前未确认封闭干燥站位")
                guard_ore_wear(ore)

            def check_cut_budget(_cell):
                # Keep guarded digs (including retries) inside the prospecting budget.
                # check_stance already enforces the stronger C-787 wear reserve.
                check_budget()
                yield from ()

            changed = False
            with closing(reach_mod.clear_line_of_sight(
                ex, state, ore, max_clear=2, reach=DIG_EYE_REACH, protected_fn=protected,
                check_stance=check_stance, before_dig=check_cut_budget,
            )) as cuts:
                for action in cuts:
                    yield action
                    result = action.get("result") or {}
                    if result.get("interrupted_by") or result.get("dimension_changed"):
                        raise Replan("钻矿清障被中断") from ApiError("interrupted", extra=result)
                    if action["op"] == "dig" and result.get("dug"):
                        cell = tuple(action["pos"])
                        if _dry_name(mining_block(ex, cell, force=True)) in AIR:
                            verified_air.add(cell)  # This opened pocket is not an unknown natural cave.
                            changed = True
            return changed

        def clear_reachable_ore(status, origin, ore):
            if (reach_mod is None or eye_to_block_dist(status, ore) > DIG_EYE_REACH
                    or ore_preserved(ore, origin) or not _safe_excavation(ex, origin, (ore,), path)):
                return None
            try:
                cleared = yield from within_budget(clear_ore_view(origin, ore), preserve_prospect=True)
            except Replan as exc:
                code, detail = failure(exc)
                if (isinstance(exc, EnvBlocked) or "抢占" in str(exc) or code not in _CLEAR_FAIL_CODES
                        or detail.get("interrupted_by") or detail.get("dimension_changed")
                        or detail.get("cause") in ("stop", "hurt", "death", "server_changed")):
                    raise
                return None
            if cleared:
                checked = _safe_status(ex, state, "overworld")
                check_ore_action(checked, origin)
                if (_in_reach(ex, checked, ore, reach=DIG_EYE_REACH)
                        and not ore_preserved(ore, origin) and _safe_excavation(ex, origin, (ore,), path)):
                    return checked
            return None

        def approach_missed(exc):
            code, detail = failure(exc)
            if (isinstance(exc, (EnvBlocked, MiningToolUnavailable)) or "抢占" in str(exc)
                    or detail.get("interrupted_by") or detail.get("dimension_changed")
                    or detail.get("cause") in ("stop", "hurt", "death", "server_changed")):
                return False
            # diamond_site also reports a bare Replan when the receipt and actual cell disagree.
            return (code in _ORE_APPROACH_MOVE_CODES
                    or (code == "localmovemiss" and isinstance(exc, LocalMoveMiss))
                    or (code == "replan" and str(exc) == "移动回执未确认到达钻矿旁的观察站位"))

        def approach_ore(status, origin, ore):
            miss = None
            try:
                stand = yield from within_budget(
                    _approach(ex, state, ore, status, dimension="overworld", protected=path,
                              known_air=known_work_air() if origin[1] <= _DIAMOND_MAX_GEN_Y else None),
                    preserve_prospect=True,
                )
            except Replan as exc:
                if not approach_missed(exc):
                    raise
                miss = exc
            else:
                if stand is not None:
                    return stand, status
                # C-777 can exhaust its candidates with None after a partial move.
                if _cell(state.pos) == origin:
                    return None, state.st

            status = _safe_status(ex, state, "overworld", force=True)
            landed = _cell(status["pos"])
            check_ore_action(status, landed)
            if landed != origin:
                if origin != path[-1] or landed[1] != origin[1] or not _stair_edge(origin, landed):
                    if miss is not None:
                        raise miss
                    raise DiamondStanceUnconfirmed("钻矿近接未确认在可回退的观察站位")
                record_advance(status["pos"])
            if vc is not None:
                # Only cool the micro-step from this stance, not the ore or corridor guidance.
                vc.mark_unreachable(_ORE_APPROACH_CACHE, ore, dimension="overworld", stance_cell=origin)
            card_hit("C-808", "钻矿微步未到达，冷却该站位的近接并从实际落脚回退")
            if (_in_reach(ex, status, ore, reach=DIG_EYE_REACH)
                    and _safe_excavation(ex, landed, (ore,), path)):
                return status, status
            return None, status

        def step_toward_ore(origin, ore):
            # One checked tread or corridor cut, then rescan and reconsider descent.
            step_limit = (2 * GUIDANCE_RADIUS if ore == radar_target else
                          _ORE_STEP_LIMIT if guided_ore is None else _ORE_GUIDANCE_REACH)
            rock = _DETOUR_ROCK if guided_ore is None else _RECOVERY_ROCK
            steps = ore_steps.get(ore, 0)
            if steps >= step_limit:
                return None
            enclosed = night_work
            if enclosed and (not enclosed_ore_stance(origin) or ore_preserved(ore, origin)):
                return None
            guard_ore_wear(ore, origin=None if ore == radar_target else origin)

            def check_action(status, cell):
                check_ore_action(status, origin)
                if night_work and not enclosed:
                    raise Replan("入夜后不沿开放洞腔近接钻矿")
                if cell is not None:
                    guard_ore_wear(ore)

            gap = _oreward_distance(origin, ore, (0, 0))
            dirs = [d for d in sorted(CARDINALS, key=lambda d: _oreward_distance(origin, ore, d))
                    if _oreward_distance(origin, ore, d) < gap]
            air = known_work_air()
            revisits = ore_revisits.get(ore)
            can_descend = not enclosed and origin[1] > ore[1]
            # Try new columns on either level before retracing an open, verified tread.
            for dy, revisit in ((0, False), (-1, False), (0, True), (-1, True)):
                if dy and not can_descend:
                    continue
                if revisit and revisits is not None and len(revisits) >= _ORE_REVISIT_LIMIT:
                    break
                for dx, dz in dirs:
                    column = origin[0] + dx, origin[2] + dz
                    if ((column in visited_columns) != revisit or column in shelter_columns
                            or (ore[1] < origin[1] and column == (ore[0], ore[2]))):
                        continue
                    target = (column[0], origin[1] + dy, column[1])
                    edge = origin, target  # Same column at a different height is a different tread.
                    if revisit and revisits is not None and edge in revisits:
                        continue
                    if origin[1] <= _DIAMOND_MAX_GEN_Y and cave_tread(ex, target, air):
                        card_hit("C-1259", "露钻近接不踏入天然洞腔")
                        continue
                    if dy:
                        # Extra headroom is needed to climb back from a one-block drop.
                        if (not safe_mine_column(ex, target, solid=_DETOUR_ROCK, force=True)
                                or _dry_name(mining_block(ex, _above(target, 2), force=True)) not in AIR):
                            continue
                    elif (not safe_horizontal_cell(
                        ex, target, solid=rock, avoid_caves=enclosed, known_air=air,
                        player_cell=origin, force=True, require_observed=True,
                    ) or (enclosed and _dry_name(mining_block(ex, _above(target, 2), force=True)) not in _DETOUR_ROCK)):
                        continue
                    if dy or revisit:
                        if not dry_footing(ex, target, _DETOUR_ROCK):
                            continue  # Never reopen rock in a visited column.
                        if revisit:
                            if revisits is None:
                                revisits = ore_revisits[ore] = set()
                            revisits.add(edge)
                            steps += 1
                            ore_steps[ore] = steps
                        try:
                            after = yield from move_local(
                                ex, state, _center(target), rng=0, max_distance=2, retries=0,
                                stop_on=("hurt", "death"), check_start=lambda st: check_action(st, None),
                            )
                        except Replan as exc:
                            if not revisit or not approach_missed(exc):
                                raise
                            check_ore_action(_safe_status(ex, state, "overworld", force=True), origin)
                            if steps >= step_limit or len(revisits) >= _ORE_REVISIT_LIMIT:
                                return None
                            continue
                        if _cell(after["pos"]) != target:
                            raise DiamondStanceUnconfirmed("沿钻矿近接后未确认在预定站位")
                        if revisit:
                            card_hit("C-948", "避开不可走方向，沿已访列的干燥承重格重新接近露钻")
                        else:
                            ore_steps[ore] = steps + 1
                        if dy:
                            card_hit("C-808", "同层受阻时沿已观察干燥台阶向暴露钻矿下一格")
                        return after["pos"]
                    cuts = (target, _above(target, 1))
                    # The recovery path must not spend the remaining iron on ordinary rock.
                    picks = (yield from prepare_branch_picks(cuts)) if guided_ore is None else _RECOVERY_PICKS
                    if picks is None:
                        continue
                    try:
                        avoid_caves = enclosed or origin[1] <= _DIAMOND_MAX_GEN_Y
                        advanced = yield from horizontal_step(
                            ex, state, target, allowed_picks=picks, solid=rock,
                            avoid_caves=avoid_caves, plug_caves=False, known_air=air,
                            before_dig=guard_enclosed_cut if enclosed else None, before_action=check_action,
                            collect_ores=ore != radar_target,
                        )
                    except MineStepUnsafe as exc:
                        if exc.stage != "cut" or _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
                            raise
                        continue
                    ore_steps[ore] = steps + 1
                    return advanced
            return None

        def skip_branch_target(ore):
            current = _cell(state.pos)
            return ((current, ore) in reported_branch_hits
                    or eye_to_block_dist(state.st, ore) > DIG_EYE_REACH + 1
                    or ore_preserved(ore, current)
                    or (night_work and not _in_reach(ex, state.st, ore, reach=DIG_EYE_REACH))
                    or (vc is not None and vc.is_unreachable(
                        "mine_diamond", ore, dimension="overworld", stance_cell=current,
                    ))
                    or not _safe_excavation(ex, current, (ore,), path))

        last_sculk_scan = None

        def scan_deep_dark():
            nonlocal last_sculk_scan
            if not self.deep_dark_goals:
                return
            here = _cell(state.pos)
            if here[1] > -24 or (last_sculk_scan is not None and math.dist(here, last_sculk_scan) < 8):
                return
            last_sculk_scan = here
            observe_mine_sculk(ex, state)
            check_ore_action(_safe_status(ex, state, "overworld"), here)

        def branch_scan():
            scan_deep_dark()
            yield from fill_prospect_lava()

        def more_branch_room(y):
            return branches_done < _MAX_BRANCH_GROUPS or (
                y <= DEEP_DIAMOND_Y and deep_branch_cuts < DEEP_DIAMOND_MIN_CUTS and last_branch_progress
            )

        def prospect_branch(origin, *, partial_recovery):
            nonlocal branch_heading, branch_hits, branch_level, branches_done, mark_extended_branch
            nonlocal deep_prospect, deep_branch_cuts, last_branch_progress
            check_budget()
            _fresh_inventory(ex, state)
            _, wear = _terrain_pick_stock(state)
            if wear < 2 or _exit_pick_stock(state) <= exit_reserve + 1:
                if deep_spine:
                    card_hit("C-968", "深层鱼骨耐久不足，保留主井与支道断点")
                raise MiningToolUnavailable("支道开凿耐久不足，请补镐以保留采钻和原出口的耐久")
            if wear <= exit_reserve + 1:
                card_hit("C-802", "鱼骨支道按石级以上总耐久保留出口")
            mark_extended_branch = branches_done >= 2 or origin[1] > DEEP_DIAMOND_Y
            if branch_level != origin[1]:
                branch_heading = heading
                if origin[1] > _DEEP_BRANCH_Y and partial_recovery and state.count("diamond") > initial:
                    card_hit("C-589", f"Y={origin[1]} 下阶受阻且已采到钻石，优先正交鱼骨续探")
            deep_prospect = origin[1] < _DEEP_LOCAL_ORE_Y
            at_diamond_depth = origin[1] <= DEEP_DIAMOND_Y
            spacing = DEEP_DIAMOND_RIB_SPACING if at_diamond_depth else DIAMOND_RIB_SPACING
            cuts_before = branch_progress.dug_blocks
            branch_hits = yield from within_budget(branch_mine_level(
                ex,
                state,
                level_y=origin[1],
                target_ores=DIAMOND_ORES,
                bonus_ores=DESCENT_SIDE_ORES,
                collect_bonus=True,
                allowed_picks=frozenset(_IRON_PICKS),
                scan_stride=1,
                rib_spacing=spacing,
                local_faces_only=True,
                interior_air=known_work_air(),
                rib_groups=1,
                dimension="overworld",
                excluded=tried_ores,
                skip_target=skip_branch_target,
                observe_stance=observe_branch_stance,
                on_landing=record_intermediate_branch_landing if deep_spine else None,
                prepare_picks=prepare_branch_picks,
                before_dig=guard_enclosed_cut if night_work else None,
                on_scan=branch_scan,
                side_sweep=sweep_side,
                track_primary_shaft=(
                    shelter is None and (resume_workings or (track_primary and origin == _cell(dry_waypoints[-1])))
                ),
                heading_override=branch_heading,
                progress=branch_progress,
                dig_resync_stances=branch_resync_stances if deep_spine else None,
                max_length=DEEP_DIAMOND_RIB_LENGTH if at_diamond_depth else HERRINGBONE_RIB_LENGTH,
                on_rib_complete=mark_deep_diamond_rib if at_diamond_depth else None,
            ), preserve_prospect=True)
            new_cuts = branch_progress.dug_blocks - cuts_before
            last_branch_progress = bool(new_cuts or branch_hits)
            if at_diamond_depth:
                deep_branch_cuts += new_cuts
                if new_cuts and not deep_spine and branches_done == _MAX_BRANCH_GROUPS:
                    card_hit("C-1584", "三组深层支道后实挖不足 120 格，继续开新岩面")
            end = path[-1]
            hx, hz = branch_heading
            advance = (end[0] - origin[0]) * hx + (end[2] - origin[2]) * hz
            advanced = branch_progress.advanced
            for ore in branch_hits:
                note_deep_ore(tuple(ore), origin[1])
            if deep_spine:
                if branch_hits:
                    reported_branch_hits.update((end, tuple(ore)) for ore in branch_hits)
                    return True  # Harvest, then replay only this unfinished group from its spine node.
                segment = path[path.index(origin) + 1:]
                if (advance == spacing and end[1] == origin[1]
                        and len(segment) == spacing
                        and memo.remember_diamond_spine(_cell(existing_shaft["entry"]), [*deep_spine, *segment])):
                    deep_spine.extend(segment)
                    tried_spine_headings.clear()
                    branches_done += 1
                    card_hit("C-968", "主井脊柱实走满一个肋骨间距，保存下一组断点")
                    return True
                tried_spine_headings.add(branch_heading)
                turn = branch_progress.turn
                if (turn in tried_spine_headings and branch_progress.turn_cut_cells
                        and branch_progress.turn_reach >= spacing):
                    tx, tz = turn
                    if (origin[0] + tx, origin[1], origin[2] + tz) not in deep_spine:
                        tried_spine_headings.remove(turn)
                        card_hit("C-1005", "已在曾封锁方向实掘并踏入一个肋骨间距，将新支道接为脊柱")
                branch_heading = next(
                    (h for h in (turn, (-hz, hx), (hz, -hx), (-hx, -hz))
                     if h is not None and h not in tried_spine_headings
                     and (origin[0] + h[0], origin[1], origin[2] + h[1]) not in deep_spine),
                    None,
                )
                return branch_heading is not None
            if branch_hits or advanced:
                branch_level = origin[1]
            if branch_hits:
                reported_branch_hits.update((end, tuple(ore)) for ore in branch_hits)
                if advance == 0:
                    return True  # Mining a face interrupted the current rib, not a new group.
            branches_done += 1
            if advanced and more_branch_room(origin[1]):
                if branch_progress.turn is not None:
                    branch_heading = branch_progress.turn
                elif advance % spacing:
                    # A short spine is not a full interval: turn instead of crowding parallel ribs.
                    branch_heading = (-hz, hx)
            return bool(branch_hits or advanced)

        def mark_diamond_depleted(ore):
            if vc is not None:
                vc.invalidate(ore, dimension="overworld")
            if memo is not None:
                memo.mark_depleted(ore, dimension="overworld", category=ore_category("diamond_ore") or "diamond_ore")
                memo.forget_seen(_KNOWN_DIAMOND, ore, dimension="overworld")

        def note_failed_diamond_dig(ore, origin, code):
            if vc is not None:
                vc.mark_unreachable("mine_diamond", ore, dimension="overworld", stance_cell=origin)
            if memo is not None:
                if code == "protected_region":
                    memo.mark_protected(ore, dimension="overworld", category="diamond_ore")
                    memo.forget_seen(_KNOWN_DIAMOND, ore, dimension="overworld")
                else:
                    memo.mark_unreachable(ore, dimension="overworld", category="diamond_ore", error_code=code)

        def sweep_vein(seed, status):
            """Dig exposed vein faces; move only to recover a missed nearby drop."""
            stance = tuple(status["pos"])
            origin = _cell(stance)
            hp, last_hurt = state.hp, state.last_hurt_at

            def guard_context():
                if not same_prospect() or state.hp < hp or state.last_hurt_at > last_hurt:
                    raise Replan("补采钻矿时角色状态变化、受击或安全抢占")

            def same_stance(sample):
                return (sample.get("on_ground") is True and not _stance_hazard(sample)
                        and tuple(sample.get("pos") or ()) == stance)

            def can_spare_dig(inventory):
                return ((not exit_reserve or _terrain_pick_stock(state)[1] > exit_reserve)
                        and _can_spare_diamond_tool(inventory))

            guard_context()
            if monotonic() >= deadline:
                return False
            connected, pending, frontier = {seed}, [seed], set()
            while pending:
                for neighbor in _ore_faces(pending.pop()):
                    if neighbor in mined_ores:
                        if neighbor not in connected:
                            connected.add(neighbor)
                            pending.append(neighbor)
                    elif neighbor not in tried_ores:
                        frontier.add(neighbor)

            inventory = state.inventory
            for _ in range(_MAX_EXTRA_DIAMOND_ORES):
                guard_context()
                if monotonic() >= deadline:
                    return False
                check_worksite(status)
                if not frontier or not can_spare_dig(inventory):
                    return True
                # §3.3 is the exposure gate. Point/section reads only revalidate
                # sight, safety and harvestability; they do not discover ore targets.
                scan = scan_blocks(ex, state, DIAMOND_ORES, radius=7, limit=64,
                                   skill_name=self.name, verify=False)
                guard_context()
                if (not scan["ready"] or bare(scan["dimension"]) != "overworld"
                        or tuple(scan["origin"] or ()) != stance or not same_stance(state.st)):
                    return False
                status = state.st
                check_worksite(status)
                hits = [block for block in scan["blocks"] if tuple(block["pos"]) in frontier]
                if memo is not None and hits:
                    record_ore_observations(state, hits, dimension="overworld", origin=status)
                hits.sort(key=lambda block: (eye_to_block_dist(status, block["pos"]), block["pos"]))
                for hit in hits:
                    if monotonic() >= deadline:
                        return False
                    ore = tuple(hit["pos"])
                    if not _in_reach(ex, status, ore, reach=DIG_EYE_REACH) or ore_preserved(ore, origin):
                        continue
                    if not _safe_excavation(ex, origin, (ore,), path):
                        continue
                    faces = tuple(_ore_faces(ore))
                    neighbors = mining_blocks(ex, faces, force=True)
                    if not all(_dry_name(neighbors.get(cell) or {}) for cell in faces):
                        continue
                    block = observe_block(ex, ore, force=True)
                    if (_dry_name(block) not in DIAMOND_ORES or block.get("diggable") is False
                            or block.get("harvest_tool_ok") is False):
                        continue
                    break
                else:
                    return True

                inventory = _fresh_inventory(ex, state)
                guard_context()
                if monotonic() >= deadline:
                    return False
                was_night_work = night_work
                check_worksite(state.st)
                if not same_stance(state.st) or (not was_night_work and night_work and ore_preserved(ore, origin)):
                    return False
                if not can_spare_dig(inventory):
                    return True
                if not (yield from within_budget(
                    ensure_pickup_space("diamond", optional=True), preserve_prospect=True, optional=True,
                )):
                    return check_budget(optional=True)
                guard_context()
                inventory = state.inventory
                if (not same_stance(state.st) or not can_spare_dig(inventory)
                        or (not was_night_work and night_work and ore_preserved(ore, origin))):
                    return False
                if not ((empty_slot_count(state) or 0) > 0 or _ore_stack_room(inventory, "diamond") >= 4):
                    return True
                before = state.count("diamond")
                tried_ores.add(ore)
                try:
                    receipt = ex.dig(list(ore), collect=True, stop_on=("hurt", "death"), retries=0)
                except Replan as exc:
                    guard_context()
                    code, detail = failure(exc)
                    if code not in _EXTRA_DIG_SKIPS or detail.get("cause") in ("stop", "hurt", "death"):
                        raise
                    if code in _DIAMOND_DIG_SKIPS:
                        note_failed_diamond_dig(ore, origin, code)
                    yield rec("dig", pos=list(ore), error_code=code, error=detail)
                    check_worksite(state.refresh_status(ex.client, max_age_s=0))
                    guard_context()
                    return False
                if vc is not None:
                    vc.invalidate(ore, dimension="overworld")
                if bare(receipt.get("dug")) in DIAMOND_ORES and not receipt.get("interrupted_by"):
                    card_hit("C-509", "原地补采达到目标后同脉的暴露钻矿")
                yield rec("dig", receipt, pos=list(ore))
                if cause := receipt.get("interrupted_by"):
                    raise Replan(f"补采钻矿中断：{cause}") from ApiError("interrupted", extra=receipt)
                try:
                    status = _safe_status(ex, state, "overworld")
                except Replan:
                    guard_context()
                    return False
                guard_context()
                check_worksite(status)
                remaining = bare(observe_block(ex, ore, force=True).get("name"))
                guard_context()
                if not remaining or remaining in DIAMOND_ORES:
                    return False
                mark_diamond_depleted(ore)
                inventory = _fresh_inventory(ex, state)
                guard_context()
                if not same_stance(status) or receipt.get("warning"):
                    return False
                if state.count("diamond") <= before:
                    if (now := monotonic()) >= deadline:
                        return False
                    pickup_deadline = min(deadline, now + 4.0)
                    pickup_target = origin

                    def approach_drop(pos):
                        nonlocal pickup_target
                        guard_context()
                        check_worksite(state.st)
                        if not same_stance(state.st):
                            return False
                        target = _cell(pos)
                        if ore[1] < origin[1] and target == _above(ore, 1):
                            target = ore  # Use the pit floor while a fresh drop is still in the air.
                        if target != origin:
                            if night_work or path[-1] != origin or not _stair_edge(origin, target):
                                return False
                            if not _standing(ex, target) or (
                                target[1] < origin[1]
                                and _dry_name(mining_block(ex, _above(target, 2), force=True)) not in AIR
                            ):
                                return False
                        guard_context()
                        timeout = pickup_deadline - monotonic()
                        if timeout <= 0:
                            return False
                        pickup_target = target
                        card_hit("C-773", "补采钻矿未自动入包，走向已核验落脚格拾取钻石")
                        yield from forage_move(ex, _center(target), rng=0.5, timeout=timeout,
                                               reason="diamond_vein_pickup", stop_on=("hurt", "death"))
                        return True  # A failed approach can still pick up the item en route.

                    yield from collect_visible_drops(ex, state, {"diamond"}, deadline=pickup_deadline,
                                                     radius=4, max_targets=1, approach=approach_drop)
                    inventory = _fresh_inventory(ex, state)
                    try:
                        status = _safe_status(ex, state, "overworld")
                    except Replan:
                        guard_context()
                        return False
                    guard_context()
                    check_worksite(status)
                    landed = _cell(status["pos"])
                    if landed not in (origin, pickup_target):
                        return False
                    if landed != origin:
                        path.append(landed)
                        waypoints.append(status["pos"])
                    if state.count("diamond") <= before:
                        return False
                    stance, origin = tuple(status["pos"]), landed
                frontier.discard(ore)
                frontier.update(cell for cell in faces if cell not in tried_ores)
            return True

        def mark_wall_route_blocked(origin, ore):
            wall_misses.add((origin, ore))
            if vc is not None:
                vc.mark_unreachable("mine_diamond", ore, dimension="overworld", stance_cell=origin)

        def wall_prospect(status, origin, *, target=None):
            if memo is None or origin[1] > _DIAMOND_MAX_GEN_Y:
                return False
            # Survey loaded walls from the mine, not from the cave side of the wall.
            for anchor in radar.cave_anchors(state, status):
                if len(surveyed_walls) >= 8:
                    break
                section = tuple(n // 16 for n in anchor)
                if section not in surveyed_walls:
                    surveyed_walls.add(section)
                    radar.scan_wall(ex, state, status, anchor)
            air = known_work_air()
            # A descending tread has three cut cells, not two. Treat its headroom
            # as part of the shaft only when the wall shell verifies it is still enclosed.
            air.update(_above(cell, 2) for prev, cell in zip(path, path[1:])
                       if prev[1] > cell[1] and _stair_edge(prev, cell))
            air.update(mined_ores)
            protected = {_above(cell, dy) for cell in chain(path, primary_route, saved_face)
                         for dy in (-1, 0, 1, 2)}
            for entry in memo.query("diamond_ore", dimension="overworld", origin=status["pos"]):
                ore = entry.pos
                distance = math.dist(origin, ore)
                if distance > GUIDANCE_RADIUS:
                    continue
                if target is not None and (ore != target or not wall_within_steps(origin, ore, _RADAR_WALL_STEPS)):
                    continue
                if target is None and len(path) > 1 and distance > _LOCAL_WALL_RADIUS:
                    continue
                if (ore in tried_ores or ore in wall_deferred or ore in protected
                        or (origin, ore) in wall_misses or (ore[0], ore[2]) in shelter_columns
                        or (vc is not None and vc.is_unreachable(
                            "mine_diamond", ore, dimension="overworld", stance_cell=origin,
                        ))
                        or entry.ore_confirmed_at is None):
                    continue
                if ore[1] not in (origin[1], origin[1] + 1):
                    continue
                if not ((target is not None or entry.cave_adjacent is True or find_natural_cave_breach_cells(
                            ex, (ore,), known_air=air, check_enclosed_air=False,
                        )) and cave_face(ex, ore, air) is True):
                    wall_misses.add((origin, ore))
                    continue
                if local_only or shelter or night_work:
                    mark_wall_route_blocked(origin, ore)
                    continue
                if not radar.lava_clear(ex, status, ore):
                    continue
                routes = wall_plan(status, ore, max_steps=_RADAR_WALL_STEPS if target is not None else None)
                if not routes:
                    mark_wall_route_blocked(origin, ore)
                    continue
                pick = _pick(state.inventory, _IRON_PICKS, 1 + 2 * len(routes[0]) + exit_reserve)
                if pick is None:
                    wall_deferred.add(ore)
                    continue
                if not (yield from ensure_pickup_space("diamond", optional=True)):
                    wall_deferred.add(ore)
                    continue

                def guard():
                    if not check_budget(optional=True):
                        return False
                    check_worksite()
                    if not same_prospect():
                        raise Replan("洞壁作业期间角色状态变化或安全抢占")
                    return not night_work

                if target is not None:
                    card_hit("C-1297", "定向矿道抵达三格内，交封闭短巷开采并封回")
                    if distance > _LOCAL_WALL_RADIUS:
                        card_hit("C-1357", "定向钻矿超出旧距离门槛，改按三步短巷核验侧面")
                result = yield from mine_wall_ore(
                    ex, state, ore, routes, known_air=air, protected=protected, pick=pick, guard=guard,
                )
                verified_air.update(air)
                if result is WallResult.MINED:
                    mark_diamond_depleted(ore)
                    tried_ores.add(ore)
                    mined_ores.add(ore)
                    _fresh_inventory(ex, state)
                    return True
                if result is WallResult.ROUTE_BLOCKED:
                    mark_wall_route_blocked(origin, ore)
                    card_hit("C-1373", "洞壁短巷未封闭或不可达，仅从当前站位跳过该钻矿")
                elif result is WallResult.DEFERRED:
                    wall_deferred.add(ore)
                    memo.mark_unreachable(ore, dimension="overworld", category="diamond_ore",
                                          error_code="diamond_wall_deferred")
            return False

        try:
            while deep_spine or len(tried_ores) < _MAX_ORES:
                check_budget()
                status = _safe_status(ex, state, "overworld")
                check_worksite(status)
                if not same_prospect():
                    raise Replan("探钻期间角色状态变化或安全抢占")
                if failed_entry is not None:
                    cool_shaft_entry(state, failed_entry, dimension="overworld")
                    failed_entry = None
                    card_hit("C-375", "井口路线受阻，冷却入口并从重新确认的干地探钻")
                    card_hit("C-463", "探钻从受阻井口切换到独立干阶")
                if vc is not None:
                    vc.clear_stance_blacklist_if_moved(status["pos"])
                origin = _cell(status["pos"])
                if origin[1] < 40:
                    from .string_gather import PASSIVE_STOCK, cut_incidental_webs

                    if state.count("string") < PASSIVE_STOCK:
                        yield from cut_incidental_webs(ex, state)
                        status = state.st if state.st.get("pos") else status
                        origin = _cell(status["pos"])
                if not dry_waypoints:
                    align_descent(status["pos"], origin)
                if (origin[1] <= 0 and origin == path[-1] and dry_waypoints
                        and shelter is None and not night_work
                        and (dcamp is None or origin[1] <= int(dcamp["depth"]) - 4)):
                    dcamp = yield from ensure_diamond_camp(
                        ex, state, status, shaft=existing_shaft,
                        walked=tuple(map(_cell, dry_waypoints)), carve=start_y > 0,
                    )
                    if dcamp is not None and _cell(state.pos) != origin:
                        status = _safe_status(ex, state, "overworld")
                        check_worksite(status)
                        landed = _cell(status["pos"])
                        if landed != origin:
                            path.append(landed)
                            waypoints.append(status["pos"])
                            visited_columns.add((landed[0], landed[2]))
                            origin = landed
                if guided_ore is not None:
                    ore_name = _dry_name(mining_block(ex, guided_ore, force=True))
                    if ore_name and ore_name not in DIAMOND_ORES:
                        mark_diamond_depleted(guided_ore)
                        raise Replan("已记钻矿现场复核已消失")
                    if not ore_name:
                        raise EnvBlocked(
                            "已记钻矿所在方块未加载，无法复核", missing_predicate="reachable_diamond",
                            searched_volume=f"钻矿 {guided_ore}", wake_on="cell_or_inventory_changed",
                        )
                    ores = [guided_ore]
                else:
                    radar.scan(ex, state, status)
                    if radar_target is not None and (
                        night_work or origin[1] < radar_target[1] - 1
                        or not radar.lava_clear(ex, status, radar_target)
                    ):
                        radar_misses.add(radar_target)
                        radar_target = None
                    if (radar_target is not None and origin in blocked_descent_origins
                            and radar_target[1] < origin[1]):
                        card_hit("C-1373", "四向下阶受阻，放弃当前站位的低层定向目标")
                        radar_target = None
                    near_radar = radar_target is not None and wall_within_steps(
                        origin, radar_target, _RADAR_WALL_STEPS,
                    )
                    if (yield from wall_prospect(status, origin, target=radar_target)):
                        if near_radar:
                            radar_target = None
                        if state.count("diamond") >= goal_qty:
                            return
                        continue
                    if near_radar:
                        wall_misses.add((origin, radar_target))
                        radar_target = None
                    scan_deep_dark()
                    status = state.st
                    yield from fill_prospect_lava(status)
                    if shelter is None and not night_work:
                        yield from within_budget(gravel.collect(ex, state, status), optional=True)
                    if origin[1] <= _DIAMOND_MAX_GEN_Y + _SCAN_RADIUS:
                        ores = _nearby(ex, state, DIAMOND_ORES, radius=_SCAN_RADIUS, limit=_MAX_ORES)
                    else:
                        ores = []
                        if not skipped_high_scan:
                            card_hit("C-513", "Y>48 跳过够不到钻石生成层的 32 格扫描")
                            skipped_high_scan = True
                    ores.extend(cell for raw in branch_hits if (cell := tuple(raw)) not in ores)
                    branch_hits = []
                    if vc is not None and ores:
                        vc.ingest_find_blocks(
                            {"blocks": [{"pos": list(o), "name": "diamond_ore"} for o in ores]},
                            dimension="overworld",
                        )
                    if memo is not None and ores:
                        record_ore_observations(
                            state,
                            [{"pos": list(o), "name": "diamond_ore"} for o in ores],
                            dimension="overworld",
                            origin=status,
                        )
                memo_ore_cells: set[tuple[int, int, int]] = set()
                on_upper_descent = (
                    not shelter and len(path) >= 2 and origin == path[-1] and origin[1] > _DEEP_BRANCH_Y
                )
                if (not ores or local_only) and memo is not None and not shelter:
                    memo_diamonds = query_harvestable_memo_ores(
                        state,
                        ("diamond_ore",),
                        dimension="overworld",
                        max_dist=DIG_EYE_REACH + 2 if local_only or on_upper_descent else 64.0,
                        excluded=tried_ores,
                        origin=status,
                    )
                    if on_upper_descent and not local_only:
                        card_hit("C-765", "中层下探限制普通台账直采，远处露钻单独用于定向开凿")
                    for _, cell in memo_diamonds:
                        if cell in tried_ores or cell in ores:
                            continue
                        if vc is not None and vc.is_unreachable(
                            "mine_diamond", cell, dimension="overworld", stance_cell=origin,
                        ):
                            continue
                        memo_ore_cells.add(cell)
                        ores.append(cell)
                retry_ore = None
                if memo is not None and guided_ore is None:
                    for entry in memo.query(_KNOWN_DIAMOND, dimension="overworld", origin=status["pos"]):
                        cell = entry.pos
                        reach = DIG_EYE_REACH if local_only else _ORE_GUIDANCE_REACH
                        if (eye_to_block_dist(status, cell) > reach or cell in tried_ores
                                or memo.is_blocked(cell, dimension="overworld", category="diamond_ore")
                                or (vc is not None and vc.is_unreachable(
                                    "mine_diamond", cell, dimension="overworld", stance_cell=origin,
                                ))):
                            continue
                        if cell not in ores:
                            name = _dry_name(mining_block(ex, cell))
                            if not name:  # An unloaded observation does not disprove the sighting.
                                continue
                            if name not in DIAMOND_ORES:
                                mark_diamond_depleted(cell)
                                continue
                        retry_ore = cell
                        if not ores or cell != ores[0] or cell in memo_ore_cells:
                            card_hit("C-787", "优先回采此前因耐久或夜间安全挂起的钻矿")
                        memo_ore_cells.discard(cell)
                        if cell in ores:
                            ores.remove(cell)
                        ores.insert(0, cell)
                        break
                def close_lower_ore(ore):
                    return (not local_only and not night_work and origin == path[-1]
                            and ore[1] < origin[1] <= _DIAMOND_MAX_GEN_Y
                            and eye_to_block_dist(status, ore) <= 4.0)

                if (radar_target is None and retry_ore is None and origin == path[-1]
                        and memo is not None and guided_ore is None
                        and not (local_only or shelter or night_work or deep_spine)):
                    def radar_eligible(entry):
                        ore = entry.pos
                        # Try a local dry stance before routing a tunnel to this face. 12-05 赛后：贴洞穴的钻矿仍走
                        # 定向封墙（不自动拾取），C-1621 的近场干阶近接不接管，免得自动拾取寻路进洞。
                        if ore in ores and close_lower_ore(ore) and entry.cave_adjacent is not True:
                            return False
                        if origin in blocked_descent_origins and ore[1] < origin[1]:
                            card_hit("C-1373", "四向下阶受阻，不再从当前站位选择低层定向目标")
                            return False
                        return (
                            ore[1] >= _MIN_Y and not ore_preserved(ore, origin)
                            and ((origin, ore) not in wall_misses or not wall_within_steps(
                                origin, ore, _RADAR_WALL_STEPS,
                            ))
                            and (ore not in ores or entry.cave_adjacent is True
                                 or math.dist(origin, ore) > _ORE_GUIDANCE_REACH)
                            and (vc is None or not vc.is_unreachable(
                                "mine_diamond", ore, dimension="overworld", stance_cell=origin,
                            ))
                        )

                    radar_target = radar.guided_target(
                        ex, state, status, excluded=tried_ores | wall_deferred | radar_misses,
                        eligible=radar_eligible,
                    )
                    if radar_target is not None:
                        if origin not in blocked_descent_origins:
                            descent_stopped = False
                        card_hit("C-1297", f"选中 64 格内避开岩浆的暴露钻矿 {radar_target}")
                        if wall_within_steps(origin, radar_target, _RADAR_WALL_STEPS):
                            continue  # The wall pass owns the last cut, never generic ore pickup.
                # A directly harvestable face takes priority over a detour or a line-of-sight cut.
                if len(ores) > 1:
                    ores.sort(key=lambda ore: not _in_reach(ex, status, ore, reach=DIG_EYE_REACH))
                memo_detour = None
                approached = set()
                for ore in ores:
                    if (memo_detour is not None or ore == radar_target or ore in tried_ores or ore in wall_deferred
                            or (not deep_spine and len(tried_ores) >= _MAX_ORES)):
                        continue
                    if vc is not None and vc.is_unreachable("mine_diamond", ore, dimension="overworld", stance_cell=origin):
                        continue
                    check_budget()
                    if ore in memo_ore_cells:
                        # 超过 5 格的台账钻矿要先走过去（0e0ba97 批量把追踪范围改成 30 时误把这里也改成了 30，12-05 赛后改回）
                        needs_move = not local_only and math.dist(origin, ore) > 5.0
                        if needs_move and (radar_target is not None or resume_workings or night_work):
                            continue  # Don't abandon a verified shaft or guided cut for an unverified detour.
                        if needs_move and on_upper_descent:
                            if not _in_reach(ex, status, ore, reach=DIG_EYE_REACH):
                                card_hit("C-765", "中层下探不为触手不及的台账钻矿离开阶梯")
                                continue
                        elif needs_move:
                            if abs(ore[1] - origin[1]) > _LEVEL_ORE_MAX_DY:
                                card_hit("C-1118", "跳过跨层台账钻矿直达，继续下探")
                                continue
                            move_failed = False
                            try:
                                yield rec("move_to", _bounded_move_to(ex, list(ore), rng=2, timeout=30.0), pos=list(ore))
                            except Replan as exc:
                                code, _ = failure(exc)
                                if (isinstance(exc, EnvBlocked) or code == "interrupted"
                                        or "抢占" in str(exc) or code not in _CLEAR_FAIL_CODES):
                                    raise
                                tried_ores.add(ore)
                                if vc is not None:
                                    vc.mark_unreachable("mine_diamond", ore, dimension="overworld", stance_cell=origin)
                                if memo is not None:
                                    memo.mark_unreachable(
                                        ore, dimension="overworld", category="diamond_ore", error_code=code,
                                    )
                                yield rec("ore_skip", pos=list(ore), error_code=code)
                                move_failed = True
                            status = _safe_status(ex, state, "overworld")
                            check_worksite(status)
                            if not same_prospect():
                                raise Replan("追踪台账钻矿期间角色状态变化或安全抢占")
                            origin = _cell(status["pos"])
                            if origin != path[-1]:
                                # Keep the shaft tip until the candidate is confirmed harvestable.
                                memo_detour = ore
                            if move_failed:
                                continue
                        if _in_reach(ex, status, ore, reach=DIG_EYE_REACH) or math.dist(origin, ore) <= 6.0:
                            if _dry_name(mining_block(ex, ore)) not in DIAMOND_ORES:
                                if memo is not None:
                                    memo.mark_depleted(ore, dimension="overworld", category="diamond_ore")
                                if vc is not None:
                                    vc.invalidate(ore, dimension="overworld")
                                tried_ores.add(ore)
                                continue
                    # Adjacent safe stances can extend reach, but not on the local-only path.
                    if eye_to_block_dist(status, ore) > DIG_EYE_REACH + (0 if local_only else 1):
                        continue
                    if ore not in memo_ore_cells:
                        note_deep_ore(ore, origin[1])
                    if ore_preserved(ore, origin) or not _safe_excavation(ex, origin, (ore,), path):
                        if ore in memo_ore_cells:
                            tried_ores.add(ore)
                        if local_only and vc is not None:
                            vc.mark_unreachable("mine_diamond", ore, dimension="overworld", stance_cell=origin)
                        continue
                    if _in_reach(ex, status, ore, reach=DIG_EYE_REACH):
                        stand = status
                    elif local_only:
                        if vc is not None:
                            vc.mark_unreachable("mine_diamond", ore, dimension="overworld", stance_cell=origin)
                        continue  # Low durability permits direct harvest only.
                    elif night_work:
                        if ore in memo_ore_cells or not enclosed_ore_stance(origin):
                            continue
                        stand = None  # Night movement uses only guarded corridor steps below.
                    else:
                        stand = None
                        if vc is None or not vc.is_unreachable(
                            _ORE_APPROACH_CACHE, ore, dimension="overworld", stance_cell=origin,
                        ):
                            approached.add((ore, origin))
                            stand, status = yield from approach_ore(status, origin, ore)
                            origin = _cell(status["pos"])
                    if stand is None and guided_ore is None:
                        stand = yield from clear_reachable_ore(status, origin, ore)
                        if stand is not None and night_work:
                            card_hit("C-654", "夜间封闭干燥矿道内清出钻矿视线")
                        if stand is None and close_lower_ore(ore):
                            def check_detour(st, cell):
                                check_ore_action(st, cell)
                                if night_work:
                                    raise Replan("入夜后不沿未封闭邻阶近接钻矿")

                            stand = yield from within_budget(approach_below_tread(
                                ex, state, ore, origin, protected=path, known_air=known_work_air(),
                                check=check_detour, landed=record_advance,
                            ), preserve_prospect=True)
                            if stand is not None:
                                status, origin = stand, _cell(stand["pos"])
                                card_hit("C-1621", "保留原踏步承重，从相邻干阶露出近场钻矿")
                        if stand is None:
                            if vc is not None and ore in memo_ore_cells:
                                vc.mark_unreachable("mine_diamond", ore, dimension="overworld", stance_cell=origin)
                    if stand is None:
                        continue
                    if memo_detour is not None:
                        if math.dist(origin, path[-1]) > 4.0:
                            path = [origin]
                        else:
                            path.append(origin)
                        waypoints.append(status["pos"])
                        visited_columns.add((origin[0], origin[2]))
                    tried_ores.add(ore)
                    yield from _hand_pick(ex, state, 1)
                    _fresh_inventory(ex, state)
                    yield from within_budget(ensure_pickup_space("diamond"), preserve_prospect=True)
                    stand = _safe_status(ex, state, "overworld")
                    check_worksite(stand)
                    _fresh_inventory(ex, state)
                    if empty_slot_count(state) == 0 and not _ore_stack_room(state.inventory, "diamond"):
                        card_hit("C-893", "主钻挥镐前复核再次满包，重新清包后才挖")
                        yield from within_budget(ensure_pickup_space("diamond"), preserve_prospect=True)
                        stand = _safe_status(ex, state, "overworld")
                        check_worksite(stand)
                    if (not _in_reach(ex, stand, ore, reach=5)
                            or ore_preserved(ore, _cell(stand["pos"]))
                            or not _safe_excavation(ex, _cell(stand["pos"]), (ore,), path)):
                        raise Replan("换镐后钻矿的安全站位或可采性已经变化，请重新观察")
                    if night_work:
                        _, wear = _terrain_pick_stock(state)
                        if not wear or (exit_reserve and _exit_pick_stock(state) <= exit_reserve):
                            raise MiningToolUnavailable("采钻须保留原出口的镐耐久")
                        if wear <= exit_reserve:
                            card_hit("C-802", "保留石级镐出洞耐久后开采已暴露钻矿")
                    before = state.count("diamond")
                    scope, epoch = state.world_scope(), ex._preempt_epoch
                    hp, last_hurt = state.hp, state.last_hurt_at
                    try:
                        yield from mine_block_batch(ex, state, (ore,), block_types=DIAMOND_ORES,
                                                    drop="diamond", count=1, max_blocks=1)
                    except DropNotCollected:
                        if not (yield from _recover_ore_drop(
                            ex, state, ore, "diamond", before, _cell(stand["pos"]), path,
                            scope=scope, epoch=epoch, hp=hp, last_hurt=last_hurt, allow_step=shelter is None,
                            check_night_worksite=check_worksite if shelter is None else None,
                        )):
                            raise
                        card_hit("C-801", "主钻掉落经延迟复核或迈步拾取入包")
                        yield rec("diamond_ore_drop_recovered", pos=list(ore), item="diamond",
                                  gained=state.count("diamond") - before, dimension="overworld")
                    except Replan as exc:
                        code, _ = failure(exc)
                        if code in _DIAMOND_DIG_SKIPS:
                            note_failed_diamond_dig(ore, origin, code)
                            _safe_status(ex, state, "overworld")
                            yield rec("ore_skip", pos=list(ore), error_code=code)
                            break
                        raise
                    mark_diamond_depleted(ore)
                    mined_ores.add(ore)
                    if local_only:
                        card_hit("C-661", "残镐确认采到近场暴露钻矿，不启动下探或支道")
                    after_mine = _safe_status(ex, state, "overworld")
                    check_worksite(after_mine)
                    landed = _cell(after_mine["pos"])
                    if landed != path[-1] and math.dist(path[-1], landed) <= 1:
                        path.append(landed)
                        waypoints.append(after_mine["pos"])
                        visited_columns.add((landed[0], landed[2]))
                    if guided_ore is not None:
                        yield from sweep_vein(ore, after_mine)
                        if state.count("diamond") >= goal_qty:
                            return
                        raise MiningToolUnavailable("已回采保留钻矿，继续探钻前请复核矿点与镐耐久")
                    if state.count("diamond") >= goal_qty:
                        if marked_group and goal_qty >= 4:
                            card_hit("C-589", f"鱼骨续挖后确认钻石达标 {state.count('diamond')}/{goal_qty}")
                        if deep_spine:
                            card_hit("C-968", f"主井鱼骨确认钻石库存达标 {state.count('diamond')}/{goal_qty}")
                            stable = True
                        else:
                            stable = yield from sweep_vein(ore, after_mine)
                        if stable and landed[1] <= 0 and not (night_work or local_only):
                            if not (deep_spine or stairs or branched or branches_done):
                                yield from within_budget(collect_bonus_ores(
                                    ex, state, protected=path, lapis_quota=not mined_lapis,
                                    redstone_limit=_REDSTONE_QUOTA_BLOCKS - mined_redstone,
                                    optional_space=True,
                                ), optional=True, preserve_prospect=True)
                            elif (state.count("lapis_lazuli") < 1
                                  and _terrain_pick_stock(state)[1] > max(_PROSPECT_PICK_USES, exit_reserve + 1)
                                  and check_budget(optional=True)):
                                card_hit("C-1235", "钻石达标后在深层站位顺扫一次 6 格青金石")
                                yield from within_budget(collect_bonus_ores(
                                    ex, state, protected=path, max_blocks=0, radius=6, lapis_quota=True,
                                    keep_last_pick=True, optional_space=True,
                                ), optional=True, preserve_prospect=True)
                        return
                    break
                else:
                    if local_only:
                        raise MiningToolUnavailable("残镐仅可直采近场暴露钻矿，继续探钻前请补镐")
                    if radar_target is None and not deep_spine and shelter is None and not bypass_shaft and origin[1] <= _MIN_Y:
                        # Flush the walked descent before attaching the fishbone to its true bottom.
                        remember_trail()
                        spine = primary_diamond_spine(existing_shaft)
                        if spine and spine_rejoin(state, origin, spine, path, saved_face):
                            deep_spine = spine
                            deep_cut_cells = branch_progress.cut_cells
                            deadline = monotonic() + _PROSPECT_BUDGET_S
                            resume_workings = True
                            branch_progress.known_air.update(_above(cell, dy) for cell in spine for dy in (0, 1))
                            branch_level = origin[1]
                            branch_heading = (self._normalize_heading(
                                spine[-1][0] - spine[-2][0], spine[-1][2] - spine[-2][2], heading,
                            ) if len(spine) > 1 else heading)
                            deep_hurt_at = state.last_hurt_at
                            check_worksite(status)
                            card_hit("C-968", "已确认主井井底，改用持续鱼骨补齐钻石配额")
                    if deep_spine:
                        route = spine_rejoin(state, origin, deep_spine, path, saved_face)
                        if not route:
                            raise Replan("主井鱼骨采钻后未找到已核验的返回支道")
                        if origin != deep_spine[-1]:
                            yield from within_budget(walk_spine_rejoin(
                                ex, state, route, scope=trail_scope, epoch=prospect_epoch,
                            ), preserve_prospect=True)
                        path[:] = deep_spine
                        waypoints[:] = [_center(cell) for cell in deep_spine]
                        if (yield from prospect_branch(deep_spine[-1], partial_recovery=False)):
                            continue
                        break  # All safe orientations from the confirmed spine node were exhausted.
                    if memo_detour is not None:
                        tried_ores.add(memo_detour)
                        check_budget()
                        if _standing(ex, path[-1]):
                            tip = list(waypoints[-1])
                            card_hit("C-765", "台账钻矿追踪落空后尝试返回已核验的阶梯末端")
                            try:
                                yield rec("move_to", _bounded_move_to(ex, tip, rng=0, timeout=15.0), pos=tip)
                            except Replan as exc:
                                code, _ = failure(exc)
                                if (isinstance(exc, EnvBlocked) or code == "interrupted"
                                        or "抢占" in str(exc) or code not in _CLEAR_FAIL_CODES):
                                    raise
                                yield rec("move_to", pos=tip, error_code=code)
                            status = _safe_status(ex, state, "overworld")
                            check_worksite(status)
                            if not same_prospect():
                                raise Replan("返回钻石阶梯期间角色状态变化或安全抢占")
                            origin = _cell(status["pos"])
                        if origin != path[-1]:
                            break  # Don't chase another ledger candidate from off the staircase.
                    distance, ore_hint = min(
                        ((eye_to_block_dist(status, ore), ore) for ore in ores
                         if ore not in tried_ores and ore not in memo_ore_cells and ore not in wall_deferred
                         and (vc is None or not vc.is_unreachable(
                             "mine_diamond", ore, dimension="overworld", stance_cell=origin,
                         ))),
                        default=(math.inf, None),
                    )
                    if distance > _ORE_GUIDANCE_REACH:
                        ore_hint = None
                    if retry_ore is not None:
                        ore_hint = retry_ore
                        distance = eye_to_block_dist(status, retry_ore)
                    if radar_target is not None:
                        ore_hint = radar_target
                    level_reach = _LEVEL_ORE_REACH if guided_ore is None else _ORE_GUIDANCE_REACH
                    if (ore_hint is not None and origin == path[-1]
                            and (ore_hint == radar_target and ore_hint[1] >= origin[1]
                                 or radar_target is None and abs(ore_hint[1] - origin[1]) <= _LEVEL_ORE_MAX_DY
                                 and distance <= (_NIGHT_ORE_REACH if night_work else level_reach))):
                        advance = yield from within_budget(step_toward_ore(origin, ore_hint), preserve_prospect=True)
                        if advance is not None:
                            landed = _safe_status(ex, state, "overworld", force=True)
                            check_ore_action(landed, _cell(advance))
                            landing = _cell(landed["pos"])
                            record_advance(landed["pos"])
                            if landing[1] < origin[1]:
                                stairs += 1
                            else:
                                card_hit("C-654", "沿已探明钻矿方向确认安全水平近接落脚")
                            if abs(ore_hint[1] - origin[1]) == _LEVEL_ORE_MAX_DY:
                                card_hit("C-808", "四格高差内的露钻方向已确认近接落脚")
                            if (guided_ore is None and radar_target is None
                                    and eye_to_block_dist(landed, ore_hint) <= DIG_EYE_REACH
                                    and not _in_reach(ex, landed, ore_hint, reach=DIG_EYE_REACH)
                                    and (yield from clear_reachable_ore(landed, landing, ore_hint)) is not None):
                                card_hit("C-808", "沿露钻方向落脚后原地清开眼距内的阻挡")
                            descent_stopped = False
                            continue
                        if (radar_target is None and not night_work and origin[1] <= 0 and ore_hint not in cave_approached
                                and (ore_hint[0], ore_hint[2]) != (origin[0], origin[2])
                                and math.dist(feet_pos(status), ore_hint) <= _CAVE_APPROACH_DISTANCE
                                and (ore_hint, origin) not in approached and not ore_preserved(ore_hint, origin)
                                and (vc is None or not vc.is_unreachable(
                                    _ORE_APPROACH_CACHE, ore_hint, dimension="overworld", stance_cell=origin,
                                ))):
                            status = _safe_status(ex, state, "overworld", force=True)
                            check_ore_action(status, origin)
                            if not night_work:
                                cave_approached.add(ore_hint)
                                card_hit("C-948", "露钻方向无可用步进，试走洞缘已核验观察站位")
                                stand, status = yield from approach_ore(status, origin, ore_hint)
                                landed = stand if stand is not None else status
                                landing = _cell(landed["pos"])
                                if landing != origin or (
                                    stand is not None and _safe_excavation(ex, origin, (ore_hint,), path)
                                ):
                                    check_ore_action(landed, landing)
                                    if landing != path[-1]:
                                        record_advance(landed["pos"])
                                    descent_stopped = False
                                    continue
                    if radar_target is not None and radar_target[1] >= origin[1]:
                        radar_misses.add(radar_target)
                        radar_target = None
                        continue  # Try another observed cluster before giving up this layer.
                    if guided_ore is not None:
                        if vc is not None:
                            vc.mark_unreachable("mine_diamond", guided_ore, dimension="overworld", stance_cell=origin)
                        raise EnvBlocked(
                            "未找到通往已记钻矿的安全近接路线", missing_predicate="reachable_diamond",
                            searched_volume=f"钻矿 {guided_ore}", wake_on="cell_or_inventory_changed",
                        )
                    if ((descent_stopped or bypass_shaft) and not (shaft_retry or shelter or night_work)
                            and memo is not None):
                        primary = memo.get_mine_shaft(dimension="overworld")
                        route = shaft_waypoints(state, primary, target_y=_MIN_Y) if primary else ()
                        # Rejoin only a recorded deep route, not the shallow cul-de-sac just attempted.
                        tread = nearby_shaft_tread(origin, route) if route and route[-1][1] <= _MIN_Y else None
                        if (tread is not None and origin != route[-1]
                                and not shaft_entry_cooling(state, primary["entry"], dimension="overworld")):
                            shaft_retry = True
                            joined = tread == origin or (yield from within_budget(
                                walk_dry_ore_route(ex, state, tread, max_radius=SHAFT_TREAD_JOIN_RADIUS),
                                preserve_prospect=True,
                            ))
                            if joined:
                                remember_trail()
                                existing_shaft = yield from within_budget(navigate_to_shaft(
                                    ex, state, target_y=_MIN_Y, dimension="overworld",
                                ), preserve_prospect=True)
                                status = _safe_status(ex, state, "overworld")
                                landed = _cell(status["pos"])
                                if landed in route and landed != origin:
                                    card_hit("C-968", "探钻从已核验的主井阶梯确认下井")
                                    primary_route = saved_shaft_route(existing_shaft)
                                    saved_face = existing_shaft.get("diamond_face", ())
                                    bypass_shaft = False
                                    path[:] = [landed]
                                    dry_waypoints.clear()
                                    waypoints[:] = [status["pos"]]
                                    resume_shallow = landed[1] > _MIN_Y
                                    resume_workings = True
                                    descent_stopped = shallow_stopped = False
                                    continue
                    if descent_stopped:
                        if not (night_work or stairs or branched or branches_done) and origin == path[-1] and origin[1] <= 0:
                            yield from collect_bonus_ores(
                                ex, state, protected=path, lapis_quota=not mined_lapis,
                                redstone_limit=_REDSTONE_QUOTA_BLOCKS - mined_redstone,
                            )
                        break
                    if origin[1] <= 0 and not surveyed_bonus:
                        observed = scan_blocks(ex, state, BONUS_ORES, radius=6, limit=4, verify=False)
                        if bare(observed["dimension"]) == "overworld":
                            record_ore_observations(state, observed["blocks"], dimension="overworld",
                                                    origin={"pos": observed["origin"]})
                        surveyed_bonus = True
                    partial_recovery = origin[1] <= _PARTIAL_BRANCH_Y and state.count("diamond") > initial
                    at_branch_level = branch_level == origin[1]
                    branch_room = more_branch_room(origin[1])
                    deep = origin[1] <= _DEEP_BRANCH_Y
                    long_middle_descent = (
                        _DEEP_BRANCH_Y < origin[1] <= _DIAMOND_MAX_GEN_Y and stairs >= DEEP_SHAFT_MIN_DROP
                    )
                    deferred_branch = branch_room and long_middle_descent and not partial_recovery
                    stop_descent = origin != path[-1] or origin[1] <= _MIN_Y or (at_branch_level and radar_target is None)
                    if (not stop_descent and origin[1] > _DIAMOND_MAX_GEN_Y
                            and not (shelter or (track_primary and deep_shaft))
                            and shallow_chunk_cooling(_cell(dry_waypoints[0]))):
                        card_hit("C-1294", "浅井区块仍在冷却，拒绝邻格重开井")
                        raise EnvBlocked(
                            "浅层下探区块仍在冷却，请换区块另开干燥井道",
                            missing_predicate="reachable_diamond", searched_volume="当前井口所在区块",
                            wake_on="chunk_moved",
                        )
                    if not stop_descent:
                        yield from sweep_lapis(origin)
                        if not stairs:
                            yield from sweep_redstone(origin)
                        align_descent(status["pos"], origin, before_cut=True)
                    downhill_ore = ore_hint if ore_hint is not None and ore_hint[1] < origin[1] else None
                    step = None
                    if (step is None and dcamp is not None and shelter is None
                            and (radar_target is None or abs(radar_target[1] - origin[1]) <= 4)
                            and origin == path[-1] and camp_tunnel_layer(origin, dcamp)
                            and _cell(_safe_status(ex, state, "overworld")["pos"]) == origin):
                        moved = yield from camp_tunnel_round(
                            ex, state, status, dcamp, picks=frozenset(_IRON_PICKS), radar=radar,
                            deadline=deadline,
                        )
                        if moved:
                            continue
                    if redirect and radar_target is None and origin == path[-1]:
                        directions = redirect_directions(redirect_route, origin, heading, redirect)
                        redirect = 0
                        if not stop_descent and not night_work:
                            step = yield from within_budget(self._restart_shallow_descent(
                                ex, state, path, visited_columns, heading, record_advance, down_step,
                                guard=guard_day_patch, directions=directions,
                            ), descending=True, preserve_prospect=True)
                            origin = path[-1]
                        if stop_descent:
                            heading = directions[0]  # At the target layer, turn the fishbone instead.
                    else:
                        directions = None
                    if step is None and not stop_descent:
                        descent_heading = heading
                        if (vc is not None and memo is not None and not (stairs or track_primary or night_work)
                                and origin[1] > _DIAMOND_MAX_GEN_Y and downhill_ore is None
                                and directions is None and _SHALLOW_REDIRECTS.get(vc) == trail_scope):
                            del _SHALLOW_REDIRECTS[vc]
                            # Long-range exposed ore is a bearing, not an approach target or a safe cut.
                            for hint in memo.query("diamond_ore", origin=status):
                                if eye_to_block_dist(status, hint.pos) > 128:
                                    break
                                dx, dz = hint.pos[0] - origin[0], hint.pos[2] - origin[2]
                                if hint.ore_confirmed_at is not None and (dx or dz):
                                    descent_heading = self._normalize_heading(dx, dz, heading)
                                    if descent_heading != heading:
                                        card_hit("C-1294", "浅层溶洞止损后，新井优先朝已观测露钻下探")
                                    break
                        step = yield from within_budget(
                            down_step(origin, descent_heading, recover_water=not deep,
                                      mark_water_recovery=not deep and branch_room
                                      and (partial_recovery or long_middle_descent),
                                      ore_hint=downhill_ore if directions is None else None, directions=directions),
                            descending=True,
                        )
                    normal_branch = (at_branch_level and not tried_upper_fishbone) or deep or partial_recovery
                    redirected_branch = entered_redirected and origin[1] <= 0 and not normal_branch
                    if (step is None and branch_room and (normal_branch or redirected_branch)
                            and _cell(_safe_status(ex, state, "overworld")["pos"]) == path[-1] == origin):
                        if redirected_branch:
                            card_hit("C-934", f"Y={origin[1]} 井底换向仍无法下阶，改试同层鱼骨")
                            deferred_branch = False
                        if (yield from prospect_branch(origin, partial_recovery=partial_recovery or redirected_branch)):
                            continue
                        if partial_recovery and not stop_descent and shelter is None:
                            card_hit("C-589", "正交鱼骨无可用落脚，回退干地绕洞")
                    if step is None and not stop_descent and shelter is None:
                        status = _safe_status(ex, state, "overworld")
                        origin = _cell(status["pos"])
                        middle_descent = origin[1] > _DEEP_BRANCH_Y
                        if origin == path[-1] and (middle_descent or not night_work):
                            tip, original_heading = len(path) - 1, heading
                            adopted_covered_route = False
                            if deferred_branch:
                                card_hit("C-841", f"Y={origin[1]} 下阶受阻，先核查绕洞及回退分叉")
                            can_detour = middle_descent and hollow_detours < _MAX_HOLLOW_DETOURS
                            if can_detour:
                                hollow_detours += 1
                                if hollow_detours == _MAX_HOLLOW_DETOURS:
                                    card_hit("C-531", "启用原上限之外的第 4 次中层绕洞")
                                step = yield from within_budget(self._detour_around_hollow(
                                    ex, state, path, visited_columns, heading, prospect_lava,
                                    record_advance, down_step, ore_hint=ore_hint, known_air=known_work_air(),
                                    before_dig=guard_night_cut if night_shaft else None, before_action=before_action,
                                    exit_reserve=exit_reserve if night_shaft else None,
                                ))
                            recovery_origin = path[-1]
                            visited_veto = (not night_work and descent_reason_origin == recovery_origin
                                            and "visited" in descent_reasons.values())
                            x, recovery_y, z = recovery_origin
                            # A failed cut can reserve a column after its initial veto was recorded.
                            visited_dead_end = visited_veto and all(
                                (x + dx, z + dz) in visited_columns for dx, dz in CARDINALS
                            )
                            if (step is None and not night_work
                                    and ((can_detour and origin[1] > 0 and recovery_origin == origin) or visited_veto)):
                                allow_visited_bridge = visited_dead_end and recovery_y not in visited_bridge_levels
                                if allow_visited_bridge:
                                    visited_bridge_levels.add(recovery_y)
                                step = yield from within_budget(self._restart_shallow_descent(
                                    ex, state, path, visited_columns, heading, record_advance, down_step,
                                    guard=guard_day_patch, allow_visited_bridge=allow_visited_bridge,
                                ), descending=True, preserve_prospect=True)
                                if (visited_veto and not allow_visited_bridge and recovery_y <= 0
                                        and path[-1] != recovery_origin):
                                    card_hit("C-1393", "钻石层下阶遇已访列否决后确认干燥横移")
                            if (step is None and not night_work and origin[1] > _DEEP_BRANCH_Y
                                    and _cell(state.pos) == origin and descent_reasons):
                                covered_shelter, covered_route, _ = _shelter_trail(state, status)
                                if (len(covered_route) > 2 and _excavatable_shelter(covered_shelter)
                                        and (len(path) == 1 or path[0] == _cell(covered_route[-1]))):
                                    # Recover the walked staircase so the existing fork can retreat from a cave lip.
                                    # Keep the current path and splice the earlier covered descent in front of it.
                                    prefix_points = list(covered_route[:-1])
                                    prefix_cells = [_cell(point) for point in prefix_points]
                                    path[:0] = prefix_cells
                                    waypoints[:0] = prefix_points
                                    dry_waypoints[:0] = list(prefix_points)
                                    visited_columns.update((x, z) for x, _, z in path)
                                    x, _, z = path[-2]
                                    original_heading = self._normalize_heading(origin[0] - x, origin[2] - z, heading)
                                    tip = len(path) - 1
                                    fork_shelter = covered_shelter
                                    adopted_covered_route = True
                                    card_hit("C-1509", f"复用已走覆盖矿梯 {len(prefix_cells)} 阶回退到 Y={origin[1]} 以下分叉")
                            if visited_dead_end:
                                tip = len(path) - 1
                            if (step is None and not night_work and (middle_descent or visited_dead_end)
                                    and tip >= (1 if origin[1] > 0 else 3)):
                                step = yield from within_budget(self._fork_after_hollow(
                                    ex, state, path, waypoints, dry_waypoints, visited_columns,
                                    tip, original_heading, prospect_lava, first_tread=1 if fork_shelter else 0,
                                    visited_dead_end=visited_dead_end,
                                    retreat_steps=8 if adopted_covered_route else None,
                                ), preserve_prospect=True)
                                if adopted_covered_route and len(path) - 1 < tip:
                                    card_hit("C-1302", "白天在受阻井底沿已走过的覆盖矿梯回退，另选干燥分叉")
                            origin = path[-1]
                    upper_stall = (step is None and not stop_descent and branch_room and not tried_upper_fishbone
                                   and 0 < origin[1] <= _DIAMOND_MAX_GEN_Y)
                    # Rewalking an existing shaft does not increment this run's excavation counter.
                    resumed_drop = (upper_stall and stairs < _UPPER_FISHBONE_MIN_STAIRS and track_primary
                                    and path[0] in primary_route
                                    and primary_route[0][1] - origin[1] >= _UPPER_FISHBONE_MIN_STAIRS)
                    upper_fishbone = upper_stall and (stairs >= _UPPER_FISHBONE_MIN_STAIRS or resumed_drop)
                    if (step is None and not stop_descent and (deferred_branch or upper_fishbone)
                            and _cell(_safe_status(ex, state, "overworld")["pos"]) == path[-1] == origin):
                        if upper_fishbone:
                            tried_upper_fishbone = True
                            if resumed_drop:
                                card_hit("C-1255", f"Y={origin[1]} 复用已登记矿梯落差，下阶受阻后尝试一次同层鱼骨")
                            else:
                                card_hit("C-1235", f"Y={origin[1]} 下探 {stairs} 级后受阻，尝试一次同层鱼骨")
                            if (yield from prospect_branch(origin, partial_recovery=False)):
                                continue
                            if descent_reasons and shelter is None:
                                blocked_diamond_tip = origin
                        elif deferred_branch and shelter is None:
                            if origin[1] > _PARTIAL_BRANCH_Y:
                                card_hit("C-841", f"Y={origin[1]} 绕洞和分叉不可用，浅于 {_PARTIAL_BRANCH_Y} 不开鱼骨")
                            else:
                                card_hit("C-841", f"Y={origin[1]} 绕洞和分叉不可用，兜底开鱼骨")
                                if (yield from prospect_branch(origin, partial_recovery=False)):
                                    continue
                            # A failed deferred fishbone must cool this deep tip, not silently retry it.
                            blocked_diamond_tip = origin
                    if step is None:
                        # Cuts or branch traversal may have exposed a new diamond at this stance.
                        if radar_target is not None:
                            if origin not in blocked_descent_origins:
                                radar_misses.add(radar_target)
                            radar_target = None
                        descent_stopped = True
                        dig_sync_stall = (
                            bool(descent_reasons) and shelter is None
                            and sum(reason == "dig_unconfirmed" for reason in descent_reasons.values()) >= 3
                        )
                        shallow_stopped = (bool(descent_reasons) and not stop_descent and shelter is None
                                           and origin[1] > _DIAMOND_MAX_GEN_Y and not dig_sync_stall)
                        if dig_sync_stall:
                            card_hit("C-1551", f"Y={origin[1]} 四向开凿大多被服务端拒绝确认，"
                                                f"按站位不同步止损而不判岩层受阻")
                        if shallow_stopped and stairs == 0 and len(descent_reasons) == len(CARDINALS):
                            if all(reason in _NON_SHAFT_VETOES for reason in descent_reasons.values()):
                                shallow_stopped = False
                                card_hit("C-924", "零级下探仅遇顶板、已访问列或流体，改为换区块唤醒")
                            elif surface_entry and all(
                                reason in (*_NON_SHAFT_VETOES, "support", "landing_air")
                                or reason.startswith("cut_not_solid:") for reason in descent_reasons.values()
                            ):
                                shallow_stopped = False
                                card_hit("C-1235", "地表下探零级且四向均非井口，改为换区块唤醒")
                        if (descent_reasons and not stop_descent and shelter is None
                                and 0 < origin[1] <= _DIAMOND_MAX_GEN_Y and not tried_upper_fishbone):
                            card_hit("C-1235", "正 Y 钻石层下阶受阻，不按浅井保留重试")
                        if (descent_reasons and not stop_descent and shelter is None
                                and _DEEP_BRANCH_Y < origin[1] <= 0 and not dig_sync_stall):
                            # A rewalk adds no stairs; this band can stall without entering deferred_branch.
                            # A stance-level dig desync is not a dead tip: keep the tip resumable.
                            blocked_diamond_tip = origin
                        continue
                    if step is False:
                        continue  # A fresh scan found a new reachable diamond face during the cut.
                    record_advance(step)
                    if path[-1][1] < origin[1]:
                        stairs += 1
                        if (downhill_ore is not None and downhill_ore == radar_target
                                and _oreward_distance(origin, radar_target, heading)
                                < _oreward_distance(origin, radar_target, (0, 0))):
                            card_hit("C-1297", "已确认朝台账露钻折向的下探落脚")
                        if shelter is not None and stairs == 1 and not shelter_trail:
                            card_hit("C-475", "保留避难坑封口，从内部确认下探落脚")
                        if stairs == 25:
                            card_hit("C-324", "超过原 24 级截断并确认第 25 级落脚")
                    if started_with_two_iron and path[-1][1] <= DEEP_DESCENT_TARGET_Y < origin[1]:
                        _fresh_inventory(ex, state)
                        _, wear = _terrain_pick_stock(state)
                        card_hit("C-413", "双铁镐开钻后确认落脚至 Y=-54 或更深")
                        yield rec("diamond_pick_budget", {"y": path[-1][1], "remaining_durability": wear},
                                  pos=list(path[-1]))
                    if path[-1][1] < origin[1]:
                        previous, tip = path[-2], path[-1]
                        previous_tread = previous if _stair_edge(previous, tip) else None
                        if stairs % 4 == 0:
                            observed = scan_blocks(ex, state, OVERWORLD_ALL_ORES, radius=8, limit=12, verify=False)
                            if bare(observed["dimension"]) != "overworld":
                                raise Replan("阶梯扫矿期间切换维度")
                            _record_descent_diamonds(memo, observed["blocks"])
                            yield from within_budget(
                                sweep_side(tip, blocks=observed["blocks"], previous_tread=previous_tread),
                                descending=True, preserve_prospect=True, return_to=tip,
                            )
                            if observed["blocks"]:
                                yield rec("diamond_prospect", observed)
                        else:
                            yield from within_budget(
                                sweep_side(tip, previous_tread=previous_tread),
                                descending=True, preserve_prospect=True, return_to=tip,
                            )
                        # The sweeper can stop one dry tread back. Rejoin the tip
                        # before the next pass applies its off-staircase stop.
                        if previous_tread is not None and _cell(state.pos) == previous_tread:
                            rejoined = yield from within_budget(_walk_edge(
                                ex, state, tuple(state.pos), _center(tip), dim="overworld",
                                scope=trail_scope, epoch=prospect_epoch, single_step=True,
                                reason="diamond_descent_rejoin",
                            ), descending=True, preserve_prospect=True)
                            if rejoined:
                                card_hit("C-875", "顺采退回上一级后，沿核验干阶回到下探末端")
                        if state.count("diamond") >= goal_qty:
                            # 12-05 赛后：C-1619 的下梯顺采可能直接把目标钻石收进包，此时本趟已达标，不再继续下探。
                            card_hit("C-1619", f"下梯顺采后钻石库存达标 {state.count('diamond')}/{goal_qty}，结束本趟")
                            return
        except Replan:
            collected = state.count("diamond")
            if initial < collected < goal_qty:
                yield self._partial(initial, collected, goal_qty)
            raise
        finally:
            if deep_spine and state.world_scope() == trail_scope and deep_spine[-1] in path:
                face = path[path.index(deep_spine[-1]):]
                if len(face) > 1:
                    memo.remember_diamond_spine(_cell(existing_shaft["entry"]), deep_spine, face=face)
            if shelter is not None:
                if len(waypoints) > 1:
                    route = [*shelter_trail[:-1], *waypoints] if shelter_trail and not continuation else waypoints
                    record_mine_trail(state, route, scope=trail_scope, extend=True, shelter=True)
            elif fork_shelter is not None:
                record_mine_trail(state, waypoints, scope=trail_scope, extend=True, shelter=True)
            elif len(waypoints) > 1 and (resume_workings or waypoints != dry_waypoints):
                record_mine_trail(state, waypoints, scope=trail_scope, extend=resume_workings or branched,
                                  allow_level=bool(deep_spine))
            remember_trail()
            if shelter is None and fork_shelter is None and shallow_stopped:
                remember_shallow_tip()
            primary_entry = (
                _cell(existing_shaft["entry"]) if track_primary and not bypass_shaft and existing_shaft is not None
                else None
            )
            stall_entry = primary_entry if primary_entry is not None else (
                _cell(dry_waypoints[0]) if dry_waypoints else None
            )
            stall_key = (
                _shallow_chunk_key(trail_scope, stall_entry)
                if vc is not None and shelter is None and stall_entry is not None and same_prospect()
                else None
            )
            if stall_key is not None and (lowest_y <= _DIAMOND_MAX_GEN_Y or state.count("diamond") >= goal_qty):
                if shallow_stalls is not None and not shallow_chunk_cooling(stall_entry):
                    shallow_stalls.pop(stall_key, None)
                if _SHALLOW_REDIRECTS.get(vc) == trail_scope:
                    del _SHALLOW_REDIRECTS[vc]

        shallow_entry_cooled = False
        if shallow_stopped and stall_key is not None and origin == path[-1] and lowest_y > _DIAMOND_MAX_GEN_Y:
            if shallow_stalls is None:
                shallow_stalls = _SHALLOW_STALLS[vc] = {}
            shallow_chunk_cooling(stall_entry)  # Discard an expired cooldown before counting a new stall.
            previous = shallow_stalls.get(stall_key)
            if not night_work and any(
                reason in ("face_air", "landing_air", "unsafe_cut") for reason in descent_reasons.values()
            ):
                _SHALLOW_REDIRECTS[vc] = trail_scope
            if previous is not None or (primary_entry is not None and origin == approached_shaft_tip):
                cool_shaft_entry(state, stall_entry, dimension="overworld", ttl_s=_SHALLOW_COOLDOWN_S, stage="inside")
                shallow_entry_cooled = True
                if previous is not None:
                    if previous.entry != stall_entry:
                        cool_shaft_entry(state, previous.entry, dimension="overworld", ttl_s=_SHALLOW_COOLDOWN_S, stage="inside")
                    shallow_stalls[stall_key] = _ShallowStall(
                        stall_entry, origin[1], monotonic() + _SHALLOW_COOLDOWN_S,
                    )
                    card_hit("C-1294", "同区块累计两次浅停，冷却区块 300 秒并换区块唤醒")
                    if previous.y != origin[1]:
                        card_hit("C-1235", f"浅井从 Y={previous.y} 到 Y={origin[1]} 仍受阻，冷却井口 300 秒")
                    else:
                        card_hit("C-896", f"Y={origin[1]} 浅井连续两次下探无进展，冷却入口 300 秒")
                        card_hit("C-962", f"Y={origin[1]} 同井深累计两次浅停，冷却井口")
                else:
                    shallow_stalls[stall_key] = _ShallowStall(stall_entry, origin[1])
                    card_hit("C-962", f"Y={origin[1]} 沿井抵达浅端后首趟受阻，直接冷却井口 300 秒")
            else:
                shallow_stalls[stall_key] = _ShallowStall(stall_entry, origin[1])
                if stairs:
                    card_hit("C-1235", f"本趟新增阶梯仍停在 Y={origin[1]}，累计浅停")

        collected = state.count("diamond")
        # The terminal foothold can be past the recorded tip after a dry bypass fails to descend.
        diamond_entry_cooled = (
            primary_entry is not None and not deep_spine and same_prospect() and descent_stopped
            and not dig_sync_stall
            and collected == initial and (approached_shaft_tip is not None or rewalked_diamond_tread)
            and blocked_diamond_tip == origin == path[-1]
        )
        if diamond_entry_cooled:
            cool_shaft_entry(state, primary_entry, dimension="overworld", ttl_s=300.0, stage="inside")
            if origin[1] <= 0:
                card_hit("C-1326", f"复走主井在 Y={origin[1]} 无安全延伸，冷却井口 300 秒")
            elif rewalked_diamond_tread:
                card_hit("C-1302", f"复走主井停在 Y={origin[1]} 的旧阶，下阶、绕洞与鱼骨均受阻，冷却井口")
            else:
                card_hit("C-1269", f"复走主井末端后在 Y={origin[1]} 下阶、绕洞与鱼骨均受阻，冷却井口 300 秒")
        if collected:
            yield self._partial(initial, collected, goal_qty)
        descent_evidence = ("；下探否决 " + ", ".join(f"{d}={why}" for d, why in descent_reasons.items())
                            if descent_reasons else "")
        wait_for_retry = shallow_stopped and not shallow_entry_cooled
        deep_retry = lowest_y <= _DIAMOND_MAX_GEN_Y and not diamond_entry_cooled and collected < goal_qty
        if deep_retry and not dig_sync_stall:
            card_hit("C-1621", "深层续探受阻，保留井道并短冷却，不锁区块")
        if dig_sync_stall:
            next_step = "本位四向开凿多数被服务端拒绝确认（站位不同步），保留井道与断点，稍后从本位重试"
        elif diamond_entry_cooled and origin[1] <= 0:
            next_step = "钻石层下阶与绕洞分叉未能延伸，井口已冷却，请换区块另开干燥井道"
        elif diamond_entry_cooled:
            next_step = "正 Y 钻石层下阶、绕洞与鱼骨均受阻，井口已冷却，请换区块另开干燥井道"
        elif shallow_entry_cooled:
            next_step = "浅层下探受阻，井口已冷却，请换区块另开干燥井道"
        elif deep_retry:
            next_step = "钻石层下探受阻，保留井道和断点，短冷却后换向续探"
        elif wait_for_retry:
            next_step = "浅层下探受阻，保留现有井道待续挖"
        else:
            if lowest_y <= DEEP_DIAMOND_Y and deep_branch_cuts < DEEP_DIAMOND_MIN_CUTS:
                next_step = (f"深层安全矿面受阻，本趟仅实挖 {deep_branch_cuts}/"
                             f"{DEEP_DIAMOND_MIN_CUTS} 格，保留断点")
            else:
                next_step = ("主井鱼骨各向均无可核验的安全延伸，保留支道断点"
                             if deep_spine else "未找到可核验的安全下阶或近场钻矿")
        raise EnvBlocked(
            f"钻石现持 {collected}/{goal_qty}，{next_step}",
            missing_predicate="dig_stance_sync" if dig_sync_stall else "reachable_diamond",
            searched_volume=f"半径 {_SCAN_RADIUS} 格暴露面，Y={start_y} 至 {lowest_y}，"
                            f"{stairs}/{descent_depth} 级阶梯，{len(tried_ores)} 个已采矿点{descent_evidence}",
            wake_on="cooldown" if (deep_retry or wait_for_retry or dig_sync_stall) else "chunk_moved",
            retry_after_s=(_DIG_UNCONFIRMED_RETRY_S if dig_sync_stall else 15.0 if deep_retry
                           else self.cooldown_s if wait_for_retry else 0.0),
        )

    @staticmethod
    def _partial(initial: int, collected: int, goal_qty: int) -> dict:
        return rec("diamond_partial", {"held": collected, "gained": collected - initial,
                                       "requested": goal_qty, "inventory_criterion": True})

    @staticmethod
    def _normalize_heading(dx: int, dz: int, fallback: tuple[int, int]) -> tuple[int, int]:
        if abs(dx) >= abs(dz) and dx != 0:
            return (1 if dx > 0 else -1, 0)
        if dz != 0:
            return (0, 1 if dz > 0 else -1)
        return fallback

    def _detour_around_hollow(
        self, ex, state, path, visited_columns, heading, prospect_lava, record_advance, down_step, *,
        ore_hint, known_air, before_dig=None, before_action=None, exit_reserve=None, max_steps=8,
    ):
        """Find a dry same-level route to a new descent, without plugging water or revisiting columns."""
        x, _, z = path[-1]
        forward = (heading if ore_hint is None
                   else self._normalize_heading(ore_hint[0] - x, ore_hint[2] - z, heading))
        straight_steps = 0
        for n in range(max_steps):
            origin = path[-1]
            x, y, z = origin
            prefer_side = straight_steps >= _HOLLOW_STRAIGHT_LIMIT
            hx, hz = forward
            sides = ((-hz, hx), (hz, -hx))
            # Give either flank priority after four dry steps without a descent.
            # If neither is safe, keep extending the forward route within the budget.
            directions = (*sides, forward) if prefer_side else (forward, *sides)
            for dx, dz in (*directions, (-hx, -hz)):
                column = (x + dx, z + dz)
                if column in visited_columns:  # Includes the most recent approach column.
                    continue
                target = (column[0], y, column[1])
                if not safe_horizontal_cell(
                    ex, target, solid=_DETOUR_ROCK, avoid_caves=True, known_air=known_air,
                    player_cell=origin, force=True,
                ):
                    continue
                cuts = tuple(_above(target, dy) for dy in (1, 0))
                snapshot = section_mining_blocks(ex, cuts)
                blocks = [mining_block(ex, cell, snapshot=snapshot) for cell in cuts]
                names = [_dry_name(block) for block in blocks]
                if any(name not in AIR and (name not in _DETOUR_ROCK or block.get("diggable") is False)
                       for name, block in zip(names, blocks)):
                    continue
                if snapshot:
                    card_hit("C-513", "中层绕洞使用区块段快照复用开凿格")
                scope, epoch = state.world_scope(), ex._preempt_epoch
                picks = yield from _terrain_picks(ex, state, names, path=path, cuts=cuts, exit_reserve=exit_reserve)
                if (yield from _rejoin_path_tip(ex, state, path, scope=scope, epoch=epoch)):
                    # A changed cut needs a fresh pick budget, not the pre-reclaim one.
                    live = mining_blocks(ex, cuts, force=True)
                    if any(_dry_name(live.get(cell, {})) != name
                           or (name not in AIR and live.get(cell, {}).get("diggable") is False)
                           for cell, name in zip(cuts, names)):
                        continue
                    card_hit("C-924", "中层绕洞备镐移位后沿核验路径回到开凿站位")
                try:
                    with closing(horizontal_step(
                        ex, state, target, allowed_picks=picks, solid=_DETOUR_ROCK,
                        avoid_caves=True, plug_caves=False, known_air=known_air, collect_ores=False,
                        before_dig=before_dig, before_action=before_action,
                        spare_pick_reserved=visited_columns if before_dig is None else None,
                    )) as flow:
                        for action in flow:
                            yield action
                            if action["op"] != "move_to" and _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
                                raise Replan("中层绕洞开凿时站位变化，停止掘进")
                except MineStepUnsafe as exc:
                    if exc.stage != "cut" or _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
                        raise
                    continue
                status = _safe_status(ex, state, "overworld")
                if _cell(status["pos"]) != target:
                    raise Replan("中层绕洞未确认目标落脚格，停止掘进")
                direction = (dx, dz)
                if prefer_side and direction in sides:
                    card_hit("C-531", "连续平绕未能下阶，确认 90° 侧向落脚")
                if n == _HOLLOW_STRAIGHT_LIMIT:
                    card_hit("C-531", "确认第 5 格水平绕洞落脚")
                straight_steps = straight_steps + 1 if direction == forward else 1
                forward = direction
                record_advance(status["pos"], hollow_detour=True)
                if n == 0:
                    card_hit("C-441", "中层下阶受阻后确认干地水平绕行落脚")
                    if before_action is not None:
                        card_hit("C-585", "夜间下阶受阻后确认干地水平绕行落脚")
                known_air.update((target, _above(target, 1)))
                prospect_lava(status, changed=True)
                step = yield from down_step(target, direction, recover_water=False)
                if step is not None:
                    if step is not False:
                        card_hit("C-441", "中层绕洞后确认恢复下阶")
                    return step
                break
            else:
                break
        return None

    def _restart_shallow_descent(
        self, ex, state, path, visited_columns, heading, record_advance, down_step, *, guard, directions=None,
        allow_visited_bridge=False,
    ):
        """Walk supported, already-open treads; never dig to cross an old column."""
        origin = path[-1]
        x, y, z = origin
        hx, hz = heading

        def safe_tread(target):
            return (safe_horizontal_cell(ex, target, solid=_DETOUR_ROCK, force=True, require_observed=True)
                    and _standing(ex, target, force=True))

        for dx, dz in directions or ((-hz, hx), (hz, -hx), heading, (-hx, -hz)):
            route = []
            reached_unvisited = False
            for gap in (1, 2, 3):
                target = (x + gap * dx, y, z + gap * dz)
                visited = (target[0], target[2]) in visited_columns
                if (visited and (not allow_visited_bridge or gap == 3)) or not safe_tread(target):
                    break
                route.append(target)
                if allow_visited_bridge and not visited:
                    reached_unvisited = True
                    break
            if len(route) < 2 or (allow_visited_bridge and not reached_unvisited):
                continue
            reason = "diamond_visited_bridge" if allow_visited_bridge else "diamond_shallow_restart"
            for target in route:
                status = _safe_status(ex, state, "overworld")
                if not guard(status):
                    return None
                if (_cell(status["pos"]) != path[-1] or not _dry_reentry_cells(ex, path[-1], (target,))
                        or not safe_tread(target)):
                    return None
                pos = list(_center(target))
                receipt = _bounded_move_to(ex, pos, rng=0, timeout=5.0)
                yield rec("move_to", receipt, pos=pos, reason=reason)
                if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                    raise Replan("浅层续挖横移中断或切换维度")
                status = _safe_status(ex, state, "overworld")
                if _cell(status["pos"]) != target or not _standing(ex, target, force=True):
                    raise Replan("浅层续挖横移未确认落脚")
                record_advance(status["pos"], hollow_detour=True)
                if target == route[0] or (allow_visited_bridge and target != route[-1]):
                    continue
                if allow_visited_bridge:
                    card_hit("C-1393", f"Y={y} 横跨 {len(route) - 1} 格已访干燥踏格，抵达首个未访列")
                    if not guard(status):
                        return None
                    return (yield from down_step(target, (dx, dz), recover_water=False))
                step = yield from down_step(target, (dx, dz), recover_water=False)
                if step is not None:
                    if step is not False:
                        card_hit("C-775", "浅层受阻改为井底横移续挖")
                    return step
            break  # A confirmed displacement is now the new tip; don't route from the old one.
        return None

    def _fork_after_hollow(
        self, ex, state, path, waypoints, dry_waypoints, visited_columns, tip, heading, prospect_lava, *,
        first_tread=0, visited_dead_end=False, retreat_steps=None,
    ):
        """Find a dry side descent from the proven trail behind the blocked tip."""
        hx, hz = heading
        sides = ((-hz, hx), (hz, -hx))
        dry_cells = list(map(_cell, dry_waypoints))
        known_air = {_above(cell, dy) for cell in dry_cells for dy in (0, 1)}
        known_air.update(_above(b, 2) for a, b in zip(dry_cells, dry_cells[1:]) if a[1] > b[1])
        retreat_window = retreat_steps or (10 if visited_dead_end else 4)
        for i in range(tip - 1, max(first_tread - 1, tip - retreat_window), -1):
            tail = path[i:]
            n = len(tail)
            # _stair_edge includes level treads; the dry trail must corroborate every edge.
            if (list(map(_cell, dry_waypoints[-n:])) != tail or list(map(_cell, waypoints[-n:])) != tail
                    or not all(_stair_edge(a, b) for a, b in zip(tail, tail[1:]))):
                break
            x, y, z = origin = tail[0]
            if visited_dead_end:
                next_x, _, next_z = tail[1]
                dx, dz = next_x - x, next_z - z
                sides = ((-dz, dx), (dz, -dx))
            options = []
            for dx, dz in sides:
                landing = (x + dx, y - 1, z + dz)
                cuts = tuple(_above(landing, dy) for dy in (0, 1, 2))
                if ((landing[0], landing[2]) not in visited_columns
                        and _safe_excavation(ex, origin, cuts, path, landing=landing)
                        and not column_touches_natural_cave(ex, cuts, prev_cell=origin, known_air=known_air)):
                    options.append(landing)
            if not options:
                continue

            # Recheck and walk each edge; an earlier hollow detour may add a flat suffix.
            while len(path) > i + 1:
                current, target = path[-1], path[-2]
                if _cell(_safe_status(ex, state, "overworld")["pos"]) != current:
                    raise Replan("探钻回退前站位变化，停止分叉")
                if not _dry_reentry_cells(ex, target, (current,)):
                    return None
                pos = list(_center(target))
                try:
                    result = ex.move_to(pos=pos, rng=0, timeout=5.0, retries=0, stop_on=("hurt", "death"))
                except Replan as err:
                    code, _ = failure(err)
                    if isinstance(err, EnvBlocked) or "抢占" in str(err) or code not in (*NAV_FAIL_CODES, "timeout"):
                        raise
                    yield rec("move_to", pos=pos, reason="diamond_fork_retreat", error_code=code)
                else:
                    yield rec("move_to", result, pos=pos, reason="diamond_fork_retreat")
                    if result.get("interrupted_by") or result.get("dimension_changed"):
                        raise Replan("探钻回退中断或切换维度，停止分叉")
                landed = _cell(_safe_status(ex, state, "overworld")["pos"])
                if landed == current:
                    return None
                if landed != target:
                    raise Replan("探钻回退未落在原路阶梯，停止分叉")
                path.pop()
                waypoints.pop()
                dry_waypoints.pop()
                if visited_dead_end and len(path) == tip - 3:
                    card_hit("C-1393", "四向均为已访列，沿已核验矿梯回退超过原三格窗口")

            for landing in options:
                try:
                    step = yield from self._cut_descent(
                        ex, state, origin, path, visited_columns, landing, prospect_lava, fork_air=known_air,
                    )
                except MineStepUnsafe as exc:
                    if exc.stage == "move" or _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
                        raise
                    continue
                if step is not None:
                    if step is not False:
                        card_hit("C-558", "沿已确认干阶回退后，确认垂直分叉的下一级落脚")
                    return step
        return None

    def _cut_descent(
        self, ex, state, origin, path, visited_columns, landing, prospect_lava, *,
        exit_reserve=None, before_dig=None, ore_preserved=None, fork_air=None,
        known_air=None, before_action=None, unknown_ok=False,
        initial_observed: _DescentObservation | None = None,
    ):
        column = (landing[0], landing[2])
        cuts = tuple(_above(landing, dy) for dy in (0, 1, 2))
        visited_columns.add(column)
        if origin != path[-1] or _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
            return None
        if (initial_observed is not None
                and initial_observed.origin == origin and initial_observed.landing == landing
                and initial_observed.n_actions == ex.n_actions
                and initial_observed.preempt_epoch == ex._preempt_epoch
                and initial_observed.scope == state.world_scope()
                and monotonic() - initial_observed.checked_at < _DESCENT_OBSERVATION_MAX_AGE_S):
            observed = initial_observed.blocks
            card_hit("C-600", "开凿前复用选向时已核验的干燥落点与切削方块")
        else:
            observed = _observe_excavation(ex, origin, cuts, path, landing=landing, force=True,
                                           unknown_ok=unknown_ok)
            if observed is None:
                return None
        names = [_dry_name(observed[cell]) for cell in cuts]
        scope, epoch = state.world_scope(), ex._preempt_epoch
        picks = yield from _terrain_picks(ex, state, names, path=path, cuts=cuts, exit_reserve=exit_reserve)
        if (yield from _rejoin_path_tip(ex, state, path, scope=scope, epoch=epoch)):
            card_hit("C-892", "备镐移位后沿核验过的干阶回到下探末端")
            observed = _observe_excavation(ex, origin, cuts, path, landing=landing, force=True,
                                           unknown_ok=unknown_ok)
            if observed is None or names != [_dry_name(observed[cell]) for cell in cuts]:
                raise MineStepUnsafe("cut", "返回阶梯末端后原开凿列已变化，重新选向")

        def guard_fork_action(status, _cell_to_cut):
            if _cell(status["pos"]) != origin:
                raise Replan("探钻分叉开凿时站位变化")
            if column_touches_natural_cave(ex, cuts, prev_cell=origin, known_air=fork_air):
                raise MineStepUnsafe("cut", "分叉目标邻接自然矿洞，停止使用该列")

        def observe_cut():
            status = _safe_status(ex, state, "overworld")
            if (_cell(status["pos"]) != origin
                    or not _safe_excavation(ex, origin, cuts, path, landing=landing, unknown_ok=unknown_ok)
                    or (known_air is not None and column_touches_natural_cave(
                        ex, landing, prev_cell=origin, known_air=known_air,
                    ))):
                prospect_lava(status, changed=True)
                raise MineStepUnsafe("cut", "阶梯开凿时出现流体或支撑变化，停止使用该列")
            if origin[1] > _DIAMOND_MAX_GEN_Y + _CUT_SCAN_RADIUS:
                card_hit("C-513", "挖后安全检查通过，Y>21 跳过 5 格钻矿扫描")
                return None
            # The callback can pause the movement before the next cell is dug.
            ores = _nearby(ex, state, DIAMOND_ORES, radius=_CUT_SCAN_RADIUS, limit=6)
            yield from ()
            for ore in ores:
                if (_in_reach(ex, status, ore, reach=_CUT_SCAN_RADIUS)
                        and (ore_preserved is None or not ore_preserved(ore, origin))
                        and _safe_excavation(ex, origin, (ore,), path)):
                    if eye_to_block_dist(status, ore) > 4:
                        card_hit("C-1603", "下探顺采钻石 reach 5")
                    return True
            return None

        def guard_descent_cut(cell):
            yield from before_dig(cell)
            if known_air is not None and column_touches_natural_cave(
                ex, cuts, prev_cell=origin, known_air=known_air,
            ):
                raise MineStepUnsafe("cut", "开凿目标邻接未核验矿洞")

        roof = observed[_above(landing, 3)]
        roof_cover = cuttable_ground_cover(_dry_name(roof), roof)
        if roof_cover:
            card_hit("C-851", "下探阶梯放行顶格外的干燥低矮地被或薄雪")
        # Let the descent pass over drops; pickup pathfinding can leave origin mid-cut.
        dest, evidence = yield from mine_step(
            ex, state, landing, allowed_picks=picks, collect_ores=(), after_dig=observe_cut,
            before_dig=guard_descent_cut if before_dig is not None else None,
            spare_pick_reserved=visited_columns if before_dig is None else None,
            plug_caves=fork_air is None,
            before_action=guard_fork_action if fork_air is not None else before_action,
            recenter_unconfirmed=True,
            ground_cover=roof_cover or any(cuttable_ground_cover(name, observed[cell]) for cell, name in zip(cuts, names)),
            gravity_cuts=any(name in STAIR_GRAVITY_BLOCKS for name in names),
        )
        if evidence:
            return False
        after = _safe_status(ex, state, "overworld")
        if _cell(after["pos"]) != landing or not all(_standing(ex, cell) for cell in path[-2:]):
            raise DiamondStanceUnconfirmed("下一级落脚或回程阶梯支撑未确认，停止下探")
        if before_dig is None and any(name.endswith("_ore") for name in names):
            card_hit("C-536", "有矿阶梯关闭挖掘内拾取并确认下阶落脚")
        return dest

    def _down_step(
        self, ex, state, origin, path, visited_columns, heading, prospect_lava, *,
        recover_water=True, exit_reserve=None, before_dig=None, ore_preserved=None,
        known_air=None, allow_cave_fallback=False, before_action=None, ore_hint=None,
        reasons=None, patch_guard=None, patch_air=None, fluid_guard=None,
        directions=None, mark_water_recovery=False,
    ):
        x, y, z = origin
        dirs = directions or (heading, *(d for d in CARDINALS if d != heading))
        rejected = {}
        if reasons is None:
            reasons = {}

        def probe(landing, *, issue=None, force=False, unknown_ok=False):
            cuts = tuple(_above(landing, dy) for dy in (0, 1, 2))
            n_actions, epoch, scope = ex.n_actions, ex._preempt_epoch, state.world_scope()
            observed = _observe_excavation(
                ex, origin, cuts, path, landing=landing, force=force, rejected=issue,
                repair=patch_guard is not None and issue is not None, known_air=patch_air or (),
                unknown_ok=unknown_ok,
            )
            if observed is not None:
                return _DescentObservation(origin, landing, n_actions, epoch, scope, monotonic(), observed)
            return None

        safe_dirs = {}
        force_probe = False

        def observe_direction(direction):
            dx, dz = direction
            label = _DESCENT_DIRECTIONS[direction]
            if (x + dx, z + dz) in visited_columns:
                reasons[label] = "visited"
                return None
            issue = _DescentRejection()
            observed = probe((x + dx, y - 1, z + dz), issue=issue, force=force_probe)
            if observed is not None:
                safe_dirs[direction] = observed
            else:
                rejected[direction] = issue
                reasons[label] = issue.reason
            return observed

        def lazy_directions():
            caves = []
            tried_cave = False
            for i, direction in enumerate(dirs):
                observed = observe_direction(direction)
                if observed is None:
                    continue
                if column_touches_natural_cave(
                    ex, observed.landing, prev_cell=origin, snapshot=observed.blocks,
                ):
                    caves.append(direction)
                    continue
                if any((x + dx, z + dz) not in visited_columns for dx, dz in dirs[i + 1:]):
                    card_hit("C-935", "下探优先开凿首个干燥非洞阶梯，暂不探测其余方向")
                yield direction
                # Try the first deferred cave before further reads; keep other
                # cave columns behind the remaining non-cave candidates.
                if caves and not tried_cave:
                    tried_cave = True
                    yield caves.pop(0)
            yield from caves

        enclosed = known_air is not None
        lazy = not enclosed and ore_hint is None and patch_guard is None
        if not lazy:
            for direction in dirs:
                observe_direction(direction)
        cave_fallback = False
        if lazy:
            ordered_dirs = lazy_directions()
        elif enclosed or len(safe_dirs) > 1:
            non_cave = [
                d for d in safe_dirs
                if not column_touches_natural_cave(ex, (x + d[0], y - 1, z + d[1]),
                                                  prev_cell=origin, known_air=known_air or ())
            ]
            if enclosed:
                # Night in a known shaft may skirt a dry cave; a sealed pit never may.
                cave_fallback = allow_cave_fallback and bool(safe_dirs) and not non_cave
                ordered_dirs = list(safe_dirs) if cave_fallback else non_cave
                for direction in safe_dirs:
                    if direction not in ordered_dirs:
                        reasons[_DESCENT_DIRECTIONS[direction]] = "face_air"
            else:
                ordered_dirs = non_cave + [d for d in safe_dirs if d not in non_cave]
        else:
            ordered_dirs = list(safe_dirs)
        if ore_hint is not None:
            habitual = ordered_dirs[0] if ordered_dirs else None
            prefer_enclosed = not enclosed and len(safe_dirs) > 1
            # Keep enclosure preference ahead of ore direction; only reorder equally safe routes.
            def ore_rank(direction):
                lateral = _oreward_distance(origin, ore_hint, direction)
                # Don't use up the ore's XZ column high above its harvestable faces.
                directly_overhead = lateral == 0 and y - 1 - ore_hint[1] > 2
                return (prefer_enclosed and direction not in non_cave, directly_overhead, lateral)

            ordered_dirs = sorted(ordered_dirs, key=ore_rank)
        for dx, dz in ordered_dirs:
            landing = (x + dx, y - 1, z + dz)
            label = _DESCENT_DIRECTIONS[dx, dz]
            if ore_hint is not None and ore_hint in (landing, _above(landing, -1)):
                card_hit("C-654", "避开会切掉钻矿或将其用作支撑的下阶")
                reasons[label] = "ore_preserved"
                continue
            try:
                step = yield from self._cut_descent(
                    ex, state, origin, path, visited_columns, landing, prospect_lava,
                    exit_reserve=exit_reserve, before_dig=before_dig, ore_preserved=ore_preserved,
                    known_air=None if cave_fallback else known_air, before_action=before_action,
                    initial_observed=safe_dirs.get((dx, dz)),
                )
                if step is not None:
                    if cave_fallback and step is not False:
                        card_hit("C-585", "夜间无封闭下阶方向时确认干燥受支撑的临洞落脚")
                    if step is not False and ore_hint is not None and ore_rank((dx, dz)) < ore_rank(habitual):
                        card_hit("C-654", "下探阶梯朝已探明钻矿折向并确认落脚")
                    return step
                reasons[label] = "changed"
            except MineStepUnsafe as exc:
                if exc.stage == "move" or _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
                    raise
                reasons[label] = exc.reason or f"unsafe_{exc.stage}"
                # Even a failed dig may change terrain without incrementing n_actions.
                safe_dirs.clear()
                force_probe = True
        card_hit("C-775", "记录下探四向否决原因")
        yield rec("descent_blocked", {"y": y, "reasons": reasons.copy()})
        unknown_reasons = {"support", "roof", "face_fluid", "unobserved"}
        if reasons and all(
            value in unknown_reasons
            or (isinstance(value, str) and value.startswith("cut_not_solid:")
                and value.split(":", 1)[1] in ("None", "", "void_air"))
            for value in reasons.values()
        ):
            # C-1554: four-way rejection made only of unread cells may still dig a dry stair.
            for dx, dz in dirs:
                if (x + dx, z + dz) in visited_columns:
                    continue
                landing = (x + dx, y - 1, z + dz)
                if ore_hint is not None and ore_hint in (landing, _above(landing, -1)):
                    continue
                issue = _DescentRejection()
                observed = probe(landing, issue=issue, force=True, unknown_ok=True)
                if observed is None:
                    continue
                try:
                    step = yield from self._cut_descent(
                        ex, state, origin, path, visited_columns, landing, prospect_lava,
                        exit_reserve=exit_reserve, before_dig=before_dig, ore_preserved=ore_preserved,
                        known_air=known_air, before_action=before_action, unknown_ok=True,
                        initial_observed=observed,
                    )
                except MineStepUnsafe as exc:
                    if exc.stage == "move" or _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
                        raise
                    continue
                if step is not None:
                    card_hit("C-1554", "钻石下阶四向只有未确认读格，挑石/土方向直接开凿")
                    return step
        remaining_patch = _MAX_STAIR_PATCH
        remaining_fluid = _MAX_DESCENT_FLUID_PLUGS
        allow_scoop = True
        fluid_vetoes = ("cut_fluid", "face_fluid")

        def bounded_patch(flow, *, fluid=False):
            nonlocal remaining_patch, remaining_fluid, allow_scoop
            with closing(flow):
                while True:
                    try:
                        action = next(flow)
                    except StopIteration as done:
                        return done.value
                    if action["op"] == "place":
                        if fluid:
                            remaining_fluid -= 1
                        else:
                            remaining_patch -= 1
                    elif action["op"] == "scoop_water":
                        # Do not retry the optional bucket action from the same tread.
                        allow_scoop = False
                    yield action

        for dx, dz in dirs:
            prior = rejected.get((dx, dz))
            if prior is None or not (prior.repairs or prior.reason in fluid_vetoes):
                continue
            landing = (x + dx, y - 1, z + dz)
            if ore_hint is not None and ore_hint in (landing, _above(landing, -1)):
                continue
            issue = _DescentRejection()
            observed = probe(landing, issue=issue, force=True)
            fluid_recovery = issue.reason in fluid_vetoes or (observed is not None and prior.reason in fluid_vetoes)
            plugged = ()
            if observed is None and fluid_recovery:
                protected = {origin, _above(origin, 1), *path}
                # Old clearance is evidence for the hit marker, not a placement veto.
                shaft_clearance = ({_above(cell, dy) for cell in {origin, *path} for dy in (-1, 0, 1)}
                                   | set(patch_air or known_air or ())) - protected
                plugged = yield from bounded_patch(plug_descent_fluids(
                    ex, state, origin, landing, protected=protected, max_blocks=remaining_fluid, guard=fluid_guard,
                    shaft_clearance=shaft_clearance, allow_scoop=allow_scoop,
                ), fluid=True)
                if plugged is None:
                    continue
                observed = probe(landing, force=True)
            elif observed is None and patch_guard is not None and 0 < len(issue.repairs) <= remaining_patch:
                if (yield from bounded_patch(_patch_descent_faces(
                    ex, state, origin, landing, issue.repairs, guard=patch_guard,
                ))):
                    observed = probe(landing, issue=_DescentRejection(), force=True)
            if observed is None:
                continue
            if fluid_recovery:
                if fluid_guard is not None and not fluid_guard(_safe_status(ex, state, "overworld"), landing):
                    continue
                if enclosed and column_touches_natural_cave(ex, landing, prev_cell=origin, known_air=known_air):
                    continue
            elif patch_guard is not None and not patch_guard(_safe_status(ex, state, "overworld")):
                break
            try:
                step = yield from self._cut_descent(
                    ex, state, origin, path, visited_columns, landing, prospect_lava,
                    exit_reserve=exit_reserve, before_dig=before_dig, ore_preserved=ore_preserved,
                    known_air=known_air, before_action=before_action, initial_observed=observed,
                )
            except MineStepUnsafe as exc:
                if exc.stage == "move" or _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
                    raise
                continue
            if step is not None:
                if step is not False:
                    if "water" in plugged:
                        card_hit("C-796", "下探遇水用方块堵住后续挖")
                    if "lava" in plugged:
                        card_hit("C-796", "下探遇岩浆盖块后续挖")
                    if not fluid_recovery and issue.repairs:
                        card_hit("C-775", "下探遇洞补块后确认落脚")
                return step
        if recover_water and not enclosed and any(
            (x + dx, z + dz) not in visited_columns
            and column_has_water(ex, [x + dx, y - 1, z + dz])
            for dx, dz in dirs
        ):
            if mark_water_recovery:
                card_hit("C-841", f"Y={y} 中层保留水障绕行，不提前切换鱼骨")
            picks = yield from _terrain_picks(ex, state, (), path=path, water_detour=True)
            recovered, new_heading = yield from plug_or_detour_water(
                ex, state, origin, heading, allowed_picks=picks, visited=visited_columns, plug=False,
                before_action=before_action,
            )
            if recovered:
                cur_st = _safe_status(ex, state, "overworld")
                cur_cell = _cell(cur_st["pos"])
                if cur_cell != origin:
                    return list(cur_st["pos"])
                ndx, ndz = new_heading
                landing = (x + ndx, y - 1, z + ndz)
                column = (landing[0], landing[2])
                if column not in visited_columns and (observed := probe(landing)) is not None:
                    try:
                        return (yield from self._cut_descent(
                            ex, state, origin, path, visited_columns, landing, prospect_lava,
                            before_action=before_action,
                            initial_observed=observed,
                        ))
                    except MineStepUnsafe as exc:
                        if exc.stage == "move" or _cell(_safe_status(ex, state, "overworld")["pos"]) != origin:
                            raise
                        return None
        return None


def _gear_alternatives(item: str) -> tuple[str, str]:
    return item, "netherite_" + item.removeprefix("diamond_")


def diamond_armor_equipped(item: str, state) -> bool:
    """Check the requested slot for the diamond piece or its netherite equivalent."""
    if item not in DIAMOND_ARMOR_ORDER or not isinstance(state.inventory.get("armor"), Mapping):
        return False
    entry = _slot_item(state.inventory, armor_equip_slot_for(item))
    return (isinstance(entry, Mapping) and bare(entry.get("name")) in _gear_alternatives(item)
            and entry.get("count", 1) > 0)


def _already_has_gear(item: str, state) -> bool:
    names = _gear_alternatives(item)
    if item != "diamond_pickaxe":
        return any(state.count(name) for name in names)
    inv = state.inventory
    return any(
        row and bare(row.get("name")) in names and row.get("count", 1) > 0
        and (row.get("durability") is None or _durable(row, 1))
        for row in (*(inv.get("items") or ()), inv.get("held"), inv.get("offhand"))
    )


def _diamond_gear_missing_input(item: str, state, stored_diamonds: int) -> tuple[str, int, int] | None:
    for ingredient, qty in RECIPES[item].ingredients:
        available = state.count(ingredient)
        if ingredient == "diamond":
            available += stored_diamonds
        elif available < qty:
            from ..loop.starter_skills import _can_prepare_gear_wood

            if _can_prepare_gear_wood(state, 0, qty, assume_no_table=False):
                continue
        if available < qty:
            return ingredient, available, qty
    return None


def diamond_gear_inputs_ready(item: str, state, *, stored_diamonds: int = 0) -> bool:
    return _diamond_gear_missing_input(item, state, stored_diamonds) is None


def _equip_diamond_armor(ex, state, item):
    if item not in DIAMOND_ARMOR_ORDER or diamond_armor_equipped(item, state):
        return False
    if getattr(ex.client, "supports", lambda _: None)("equip") is False:
        return False
    piece = next((name for name in reversed(_gear_alternatives(item)) if state.count(name)), None)
    if piece is None:
        return False
    try:
        yield from equip_item(ex, state, piece, armor_equip_slot_for(item))
    except Replan as exc:
        if failure(exc)[0] != "unsupported_api":
            raise
        return False
    return diamond_armor_equipped(item, state)


def _known_stored_diamonds(state, dimension: str) -> int:
    memo = _world_memo(state)
    camp = memo.get_camp(dimension=dimension) if memo is not None else None
    if camp and (camp.get("chest") or camp.get("chests")):
        return camp["stored_items"].get("diamond", 0)
    return 0


_NIGHT_CRAFT_PREDICATE = "night_work_safe"
_NIGHT_CRAFT_BLOCK = "夜间矿口/矿道外围安全条件不足，待避难封洞或天亮后合成"


def _diamond_craft_stance_block(st) -> str:
    if not _grounded_dry_status(st, None):
        card_hit("C-911", "未确认干燥落地，暂不派发钻装合成或穿戴")
        return "钻装作业未确认干燥站位，请先安全落地"
    return ""


def _diamond_craft_night_block(state, st) -> str:
    if (is_night_shelter_window(st) and st.get("pos") and shelter_at_stance(state, st) is None
            and is_in_known_mine(state, st["pos"])
            and (not safe_for_night_work(state, st, clear_dist=12.0)
                 or observed_missing_mine_roof(state, st["pos"]))):
        card_hit("C-827", "已知矿口夜间敌情或顶板不安全，不派发钻装合成")
        return _NIGHT_CRAFT_BLOCK
    return ""


def _defer_diamond_night_craft():
    card_hit("C-827", "夜间矿口未通过开工复核，钻装合成挂起且未发作业动作")
    raise EnvBlocked(_NIGHT_CRAFT_BLOCK, missing_predicate=_NIGHT_CRAFT_PREDICATE,
                     searched_volume="站位自然矿顶及周围 12 格敌情", wake_on="chunk_moved")


def diamond_craft_hold_released(error: EnvBlocked, state: State, st: Mapping) -> bool:
    return (error.missing_predicate == _NIGHT_CRAFT_PREDICATE and st.get("ready") is True
            and (not is_night_shelter_window(st) or shelter_at_stance(state, st) is not None))


@register
class CraftDiamondGear(Skill):
    name = "craft_diamond_gear"
    description = "寻找或制作指定钻石装备，并就地穿戴已有或新取得的护甲"
    params = {"item": Param(str, "钻石装备", choices=("diamond_pickaxe", *DIAMOND_ARMOR_ORDER))}
    goal = "gear:{item}"
    verified = "live"

    @classmethod
    def blocked(cls, state) -> str:
        if any(_already_has_gear(item, state) and not diamond_armor_equipped(item, state)
               for item in DIAMOND_ARMOR_ORDER):
            st = state.snapshot()
            return _world_block(st) or _diamond_craft_stance_block(st)
        missing = [item for item in cls.params["item"].choices if not _already_has_gear(item, state)]
        if not missing:
            return ""
        st = state.snapshot()
        if reason := _world_block(st):
            return reason
        stored = _known_stored_diamonds(state, bare(st.get("dimension")))
        minimum = min(qty for item in missing for ing, qty in RECIPES[item].ingredients if ing == "diamond")
        available = state.count("diamond") + stored
        if available < minimum:
            if available or len(missing) < len(cls.params["item"].choices):
                card_hit("C-226", "现有钻石不足任一未拥有钻装的最低配方，拒绝合成")
            return f"背包和已知营地箱钻石不足，至少需要 {minimum} 颗"
        if any(diamond_gear_inputs_ready(item, state, stored_diamonds=stored) for item in missing):
            return _diamond_craft_night_block(state, st) or _diamond_craft_stance_block(st)
        return "背包及已知营地箱的钻石或木料不足，尚不能制作缺少的钻石装备"

    def can_start(self, state) -> bool:
        item = self.args["item"]
        if _already_has_gear(item, state):
            if item == "diamond_pickaxe" or diamond_armor_equipped(item, state):
                return True
            st = state.snapshot()
            return not (_world_block(st) or _diamond_craft_stance_block(st))
        st = state.snapshot()
        if _world_block(st):
            return False
        stored = _known_stored_diamonds(state, bare(st.get("dimension")))
        if missing := _diamond_gear_missing_input(item, state, stored):
            ingredient, available, needed = missing
            card_hit("C-226", f"{item} 配方缺 {ingredient}（{available}/{needed}），拒绝合成")
            return False
        return not (_diamond_craft_night_block(state, st) or _diamond_craft_stance_block(st))

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        item = args["item"]
        if _already_has_gear(item, state):
            return ()
        ingredients = RECIPES[item].ingredients
        if not diamond_gear_inputs_ready(item, state):
            return ()  # 取回已知箱内钻石前，无法预留完整配方。
        # 缺棍时现做，只预留已在背包的直接配料。
        return tuple((ingredient, usable, "consume") for ingredient, count in ingredients
                     if (usable := min(state.count(ingredient), count)))

    def run(self, ex, state):
        item = self.args["item"]
        _fresh_inventory(ex, state)
        if _already_has_gear(item, state):
            if item in DIAMOND_ARMOR_ORDER and not diamond_armor_equipped(item, state):
                _safe_status(ex, state)
                if (yield from _equip_diamond_armor(ex, state, item)):
                    card_hit("C-475", f"就地穿戴已有 {item} 或同部位下界合金护甲")
            return
        status = _safe_status(ex, state)
        dim = bare(status["dimension"])
        shelter = shelter_at_stance(state, status)
        in_mine = dim == "overworld" and is_in_known_mine(state, status["pos"])
        night_work = in_mine and is_night_shelter_window(status)
        if shelter is None and night_work and (
            not safe_for_night_work(state, status, clear_dist=12.0, client=ex.client)
            or _natural_mine_roof(ex, status["pos"]) is not True
        ):
            _defer_diamond_night_craft()
        enclosed = None
        if shelter is None and in_mine:
            if night_work:
                enclosed = _shelter_trail(state, status)[0]
            elif _shelter_trail(state, status)[0] is not None:
                card_hit("C-778", "白天在旧避难矿道按正常矿道流程合成钻装")
        scope, epoch, stance = state.world_scope(), ex._preempt_epoch, _cell(status["pos"])
        start_actions = ex.n_actions

        def check_local_worksite():
            st = _safe_status(ex, state, dim)
            if state.world_scope() != scope or ex._preempt_epoch != epoch or _cell(st["pos"]) != stance:
                raise Replan("钻石装备合成期间工作站位已变化或被抢占")
            if (sealed_site := shelter or enclosed) is not None:
                _require_diamond_shelter_seal(ex, state, sealed_site, st)
            if night_work or enclosed is not None:
                if reason := _diamond_night_work_blocker(ex, state, st):
                    if shelter is None and ex.n_actions == start_actions:
                        _defer_diamond_night_craft()
                    raise Replan(reason)

        names = _gear_alternatives(item)
        ingredients = RECIPES[item].ingredients
        loot_goals = dict.fromkeys(names, 1)
        diamonds_needed = next(count for ingredient, count in ingredients if ingredient == "diamond")
        if (state.count("diamond") < diamonds_needed
                and _known_stored_diamonds(state, dim)):
            loot_goals["diamond"] = diamonds_needed
        if shelter is None and enclosed is None and not (in_mine and diamond_gear_inputs_ready(item, state)):
            yield from _nearby_loot(ex, state, loot_goals, status)
        if _already_has_gear(item, state):
            yield from _equip_diamond_armor(ex, state, item)
            return
        _fresh_inventory(ex, state)
        if (item == "diamond_pickaxe" and state.count("stick") < 2
                and diamond_gear_inputs_ready(item, state)):
            from ..loop.starter_skills import _prepare_gear_sticks

            card_hit("C-397", "钻石够三颗，就地备木棍制钻镐")
            yield from _prepare_gear_sticks(
                ex, state, 2, check_safety=check_local_worksite,
            )
        for ingredient, count in ingredients:
            if state.count(ingredient) < count:
                raise Replan(f"合成 {item} 缺材料：需要 {count} 个 {ingredient}，请先补足")

        def craft_and_equip(pos=None):
            yield from craft_recipe(ex, state, item, table_pos=pos, shelter_only=shelter is not None,
                                    check_request=check_local_worksite)
            if not _already_has_gear(item, state):
                raise Replan("钻石装备合成后未确认可用成品，检查背包和耐久")
            if item in DIAMOND_ARMOR_ORDER:
                card_hit("C-397", f"确认已合成 {item}，尝试就地穿戴")
                check_local_worksite()
                equipped = yield from _equip_diamond_armor(ex, state, item)
                if equipped and (shelter is not None or in_mine):
                    card_hit("C-475", f"在矿道或封口避难所合成并穿戴 {item}")

        try:
            if shelter is not None:
                check_local_worksite()
                yield from craft_and_equip()
            else:
                exit_reserve = (enclosed.get("exit_pick_uses") or 0) if enclosed is not None else 0
                can_excavate = enclosed is None or _exit_pick_stock(state) > exit_reserve + 1

                def spare_excavation_tool(rock):
                    if _exit_pick_stock(state) <= exit_reserve + 1:
                        return None
                    required = required_picks_for_ore(rock)
                    picks = ("stone_pickaxe", "copper_pickaxe")
                    if required:
                        picks = tuple(pick for pick in picks if pick in required)
                    if tool := _pick(state.inventory, picks, 2):
                        card_hit("C-943", f"用 {tool} 开工作台侧龛，保留铁级返程镐")
                        return tool
                    return None

                # If the iron stock is reserved for the return, only cut with a durable spare.
                conserve_iron = enclosed is not None and can_excavate and not (
                    _pick(state.inventory, _IRON_PICKS, 2) and _terrain_pick_stock(state)[1] > exit_reserve + 1
                )
                yield from temp_station(
                    ex, state, state.st, work=craft_and_equip, check=check_local_worksite,
                    excavate=can_excavate, excavation_tool=spare_excavation_tool if conserve_iron else None,
                )
        except Replan as exc:
            mark_shelter_craft_path_blocked(ex, state, shelter, exc, item=item)
            raise
