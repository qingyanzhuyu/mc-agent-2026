"""Observe, plan and execute short mine-exit treads."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import mine_return, nav_control
from .action_cell_backoff import attempt_cell_action, cell_action_blocked
from .base import failure, rec
from .camp_plan import is_protected_cell
from .items import (
    AIR, MINE_WORKSTATION_FLOORS, PICKAXE_ORDER, PLACEABLE_BLOCKS, STONE_OR_BETTER_PICKS,
    bare, is_clear_space, is_safe_solid_floor, pick_placeable, total_placeable,
)
from .mining import CARDINALS, SOLID_SUPPORT, WATER_BLOCKS, matches_fluid, prepare_mining_pick, recenter_for_dig
from .mining_terrain import has_mining_view, mining_blocks, section_mining_blocks
from .nav import overlaps_player_aabb
from .night_shelter import _hostile_dist, hostile_clear
from .ore_ledger import required_picks_for_ore
from .shelter_terrain import needs_dry_state
from .sightline import DIG_EYE_REACH, Cell, block_cell, can_reach_block, feet_pos
from .terrain_scan import OCCLUDED, WATERLOGGABLE_OR_SNOW_PROPS
from .voxel_cache import get_block_snapshot

STOP_ON = ("hurt", "death")
HURT_WINDOW_S = 2.0
STARVATION_TICK_LIMIT = 1.5
MOVE_ERRORS = mine_return._ROUTE_ERRS | {"target_solid", "target_unloaded"}
_STEP_ERRORS = (MOVE_ERRORS | mine_return._STEP_DIG_ERRORS
                | (mine_return._STEP_PLACE_ERRORS - mine_return._STEP_PLACE_BLOCK_ON))
_SOFT = mine_return._SOFT_HAND_DIG - mine_return._FALLING_ROOF
_GRAVITY_CAP = mine_return._FALLING_ROOF
_NO_PICK = _SOFT | _GRAVITY_CAP
_MAX_CAP_LAYERS = 2
_STATIC_HARVESTABLE = _SOFT | mine_return._TABLE_RECESS_ROCK | {
    "cobblestone", "deepslate", "cobbled_deepslate", "calcite", "dripstone_block",
    "sandstone", "red_sandstone", "terracotta", "netherrack", "basalt", "smooth_basalt",
    "blackstone", "mossy_cobblestone", "stone_bricks",
    "coal_ore", "copper_ore", "iron_ore", "deepslate_coal_ore", "deepslate_copper_ore", "deepslate_iron_ore",
}
_MINEABLE = _SOFT | SOLID_SUPPORT
_UNSAFE = mine_return._FALLING_ROOF | {"void_air", "powder_snow", "fire", "soul_fire", "magma_block", "cactus",
                                      "campfire", "soul_campfire", "pointed_dripstone", "suspicious_sand",
                                      "suspicious_gravel", "kelp", "kelp_plant", "seagrass", "tall_seagrass"}
_FLOORS = SOLID_SUPPORT | _SOFT | frozenset(PLACEABLE_BLOCKS) | MINE_WORKSTATION_FLOORS | {"bedrock", "obsidian"}
# A workstation can support walking, but is not a reference for jump placement (§4.3).
_PILLAR_INTERACTIVE_SUPPORT = MINE_WORKSTATION_FLOORS | {
    "chest", "trapped_chest", "barrel", "ender_chest", "anvil", "chipped_anvil", "damaged_anvil",
}
PICK_RESERVE = 6
PILLAR_RESERVE = 2
MIN_PILLAR_RISE = 3
MAX_PILLAR_RISE = 24
CUT_PILLAR_MIN_RISE = 6
CUT_PILLAR_RESERVE = 8
_PILLAR_READ_LAYERS = 4
_MIN_ASCENT_RUN = 3
_MAX_ASCENT_RUN = 4
LEVEL_BYPASS_HOPS = 8
RIVER_BYPASS_HOPS = 24
_RIVER_BYPASS_MIN_Y = 36
_BYPASS_PICK_BUDGET = 24
_LEVEL_ESCAPE_HOPS = 4
_LEVEL_ESCAPE_PICK = 16
LAST_LINK_ROCK = mine_return._TABLE_RECESS_ROCK | {
    "cobblestone", "deepslate", "cobbled_deepslate", "calcite", "dripstone_block", "smooth_basalt",
    "sandstone", "red_sandstone", "terracotta", "mossy_cobblestone", "stone_bricks",
}
LAST_LINK_MAX_ROCK = 2


def starving(st):
    return st.get("food", 20) <= 0


def starvation_exit_unsafe(st):
    if st.get("health", 20) <= 4.0:
        return True
    # §3.1 reports the nearest hostile within 24 blocks, so no extra scan is needed.
    hostile = st.get("nearest_hostile")
    if not hostile:
        return False
    dist = _hostile_dist(hostile, st.get("pos"))
    return dist is None or dist <= 16.0


def exit_environment_unsafe(state, st):
    return (any(st.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
            or state.get_in_wall() is not None or state.has_contact_fire(st))


def is_starvation_hurt(hurt):
    if not hurt or bare(hurt.get("source")) not in ("starve", "starvation") or hurt.get("source_entity"):
        return False
    damage = hurt.get("damage")
    return damage is None or 0 < damage <= STARVATION_TICK_LIMIT


def exit_stop_on(state, st=None):
    """Only a dry, unthreatened starvation exit drops the gateway's generic hurt stop."""
    st = state.st if st is None else st
    if starving(st) and not starvation_exit_unsafe(st) and not exit_environment_unsafe(state, st):
        hurt = state.get_recent_hurt(max_age_s=HURT_WINDOW_S)
        if hurt is None or is_starvation_hurt(hurt):
            card_hit("C-925", "饥饿返表动作保留死亡中断，不因饥饿扣血急停")
            return ("death",)
    return STOP_ON


def _needs_section_props(kind):
    # A deepslate axis or grass_block snowy flag cannot change dry footing or dig safety.
    return kind not in _STATIC_HARVESTABLE or needs_dry_state(kind)


def _section_blocks(ex, cells, *, force=False, solid_only=()):
    blocks = ex.client.terrain_view.blocks(
        cells, dimension=ex.state.st.get("dimension"), need_props=_needs_section_props,
        need_harvest=False, max_age_s=0 if force else None, solid_only=solid_only,
    )
    for block in blocks.values():
        # The view's synthesized reach field is not a live harvest observation.
        block.pop("harvest_tool_ok", None)
    return blocks


def read(ex, cells, *, snapshot=None, force=False):
    if not has_mining_view(ex):
        # Preserve fresh observations on the legacy path without section invalidation.
        return mining_blocks(ex, cells, force=True)
    if snapshot is None:
        cells = tuple(cells)
        snapshot = _section_blocks(ex, cells, force=force)
    return mining_blocks(ex, cells, force=force, snapshot=snapshot)


def name(block):
    return bare(block.get("name"))


def complete(cells, blocks):
    return all(name(blocks.get(p) or {}) for p in cells)


def dry(block):
    n = name(block)
    return bool(n) and n not in _UNSAFE and not matches_fluid(block)


def harvestable(ex, cell, block, *, recheck=False):
    if not recheck:
        if not dry(block) or block.get("diggable") is False:
            return False
        if not has_mining_view(ex):
            return block.get("harvest_tool_ok") is not False
        if name(block) in _STATIC_HARVESTABLE:
            # Cut callers already checked reach and the available pick tier.
            if "harvest_tool_ok" not in block:
                card_hit("C-572", "常见干燥岩土已核验可达与镐级，省去逐格采掘复核")
            return block.get("harvest_tool_ok") is not False
    try:
        live = get_block_snapshot(ex.client, list(cell), force=True)
    except ApiError as err:
        if err.code in ("not_loaded", "bad_args"):
            return False
        raise
    return (name(live) == name(block) and dry(live) and live.get("diggable") is not False
            and live.get("harvest_tool_ok") is not False)


def floor(block):
    n = name(block)
    return dry(block) and (n in _FLOORS or n.endswith(("_planks", "_log", "_wood", "_stem", "_hyphae")))


def clear(block):
    return dry(block) and is_clear_space(block)


def _stable_roof(block, *, cap=False):
    return clear(block) or floor(block) or (cap and _dry_gravity(block))


def above(cell, dy):
    return cell[0], cell[1] + dy, cell[2]


def center(cell):
    return cell[0] + 0.5, cell[1], cell[2] + 0.5


def stance_cells(cell):
    return above(cell, -1), cell, above(cell, 1)


def footing(cell, blocks, *, surface=False, gravity_cap=False):
    support, feet, head = stance_cells(cell)
    base = blocks.get(support) or {}
    stable = floor(base) or (surface and (
        (dry(base) and is_safe_solid_floor(base)) or (gravity_cap and _dry_gravity(base))))
    if not (stable and clear(blocks.get(feet) or {}) and clear(blocks.get(head) or {})):
        return False
    if not surface and name(base) in MINE_WORKSTATION_FLOORS:
        card_hit("C-640", "矿道返表核验整格工位承重")
    return True


def fingerprint(block):
    return name(block), dry(block), block.get("diggable") is False


def pick_stock(state):
    items = list(state.inventory.get("items") or ())
    for hand in ("held", "offhand"):
        held = state.inventory.get(hand) or {}
        if bare(held.get("name")) in PICKAXE_ORDER and not any(
            bare(e.get("name")) == bare(held.get("name")) and (held.get("slot") is None or held["slot"] == e.get("slot"))
            for e in items
        ):
            items.append(held)
    stock = []
    for item in items:
        kind = bare(item.get("name"))
        if kind in PICKAXE_ORDER:
            durability = item.get("durability")
            left = durability[0] if isinstance(durability, (list, tuple)) and durability and type(durability[0]) is int else None
            if left is None or left > 0:
                stock.append((kind, left))
    return stock


def has_exit_pick(stock, hard):
    if hard:
        return bool(capable_picks(stock, hard))
    # With no visible short tread, a healthy stone-or-better pick is enough.
    return any(item in STONE_OR_BETTER_PICKS and (left is None or left > PICK_RESERVE) for item, left in stock)


def has_bypass_pick_budget(stock):
    """Budget a longer bypass on one stone-or-better pick, not combined wear."""
    covered = any(item in STONE_OR_BETTER_PICKS and (left is None or left >= _BYPASS_PICK_BUDGET)
                  for item, left in stock)
    if stock and not covered:
        card_hit("C-920", "无单把石镐及以上满足平绕耐久预算")
    return covered


def capable_picks(stock, hard, *, reserve=PICK_RESERVE):
    allowed = frozenset(PICKAXE_ORDER)
    for n in hard:
        if tier := required_picks_for_ore(n):
            allowed = allowed.intersection(tier)
    return frozenset(item for item, left in stock if item in allowed and (left is None or left >= reserve + len(hard)))


def faces(cell):
    x, y, z = cell
    return (cell, *((x + dx, y + dy, z + dz) for dx, dy, dz in mine_return._BLOCK_FACES))


def _dry_gravity(block):
    return name(block) in _GRAVITY_CAP and not matches_fluid(block)


def intact_gravity_footing(read, cell, blocks):
    """Standing or walking on intact sand/gravel doesn't need a skyward cut path."""
    base = above(cell, -1)
    if not (_dry_gravity(blocks.get(base, {})) and footing(cell, blocks, surface=True, gravity_cap=True)):
        return False
    column = tuple(above(base, -dy) for dy in range(1, _MAX_CAP_LAYERS + 1))
    under = read(column)
    for p in column:
        block = under[p]
        if not _dry_gravity(block):
            return floor(block) or (dry(block) and name(block).endswith("_terracotta"))
    return False


def _surface_gravity_cap(read, cell, sky_open):
    """Return the first air Y of a dry one- or two-block cap, not a buried seam."""
    if sky_open is None:
        return None
    column = tuple(above(cell, dy) for dy in range(_MAX_CAP_LAYERS + 2))
    blocks = read(column)
    if not _dry_gravity(blocks[cell]):
        return None
    for layers in range(1, _MAX_CAP_LAYERS + 1):
        if _dry_gravity(blocks[column[layers]]):
            continue
        air = column[layers]
        if not all(_pillar_air(blocks[p]) for p in column[layers:layers + 2]):
            return None
        sides = {p for core in column[:layers + 2] for p in faces(core)[1:]
                 if p[1] == core[1]}
        shell = read(sides)
        if all(_pillar_dry(shell[p]) or _dry_gravity(shell[p]) for p in sides) and sky_open(air):
            return air[1]
        return None
    return None


def _surface_gravity_floor(read, cell, sky_open, *, rim_y=None):
    if sky_open is None:
        return False
    rim_y = cell[1] if rim_y is None else rim_y
    base = above(cell, -1)
    under = read(above(base, -dy) for dy in range(_MAX_CAP_LAYERS + 1))
    for dy in range(1, _MAX_CAP_LAYERS + 1):
        backing = above(base, -dy)
        if not _dry_gravity(under[backing]):
            return (floor(under[backing])
                    and _surface_gravity_cap(read, above(backing, 1), sky_open) == rim_y)
    return False


def _cut_rim(read, cell, sky_open, *, blocks=None):
    """None for an ordinary cut, False for unproven gravity, otherwise original rim Y."""
    roof = above(cell, 1)
    if blocks is None:
        blocks = read((cell, roof))
    for p in (cell, roof):
        if name(blocks[p]) in _GRAVITY_CAP:
            rim = _surface_gravity_cap(read, p, sky_open)
            return False if rim is None else rim
    return None


def _cut_faces_dry(blocks, cell, rim):
    return all(dry(blocks[p]) or (rim is not None and _dry_gravity(blocks[p]))
               for p in faces(cell))


def _can_cut(cell, block, *, cap=False, geometry=False):
    n = name(block)
    return (not is_protected_cell(cell) and block.get("diggable") is not False
            and (n in _MINEABLE or (cap and _dry_gravity(block)) or (geometry and n == OCCLUDED)))


@dataclass(frozen=True, slots=True)
class Step:
    dest: Cell
    cuts: tuple[Cell, ...] = ()
    pad: Cell | None = None
    hard: tuple[str, ...] = ()
    level_escape: bool = False


def _level_clearance(dest):
    x, y, z = dest
    return (above(dest, -1), above(dest, 2),
            *((x + dx, y + dy, z + dz) for dx, dz in CARDINALS for dy in (0, 1)))


def _safe_level(cells, blocks, *, geometry=False):
    base, roof, *walls = cells
    return ((floor(blocks[base]) or geometry and name(blocks[base]) == OCCLUDED)
            and (_stable_roof(blocks[roof]) or geometry and name(blocks[roof]) == OCCLUDED)
            and all(dry(blocks[p]) for p in walls))


def _bypass_probes(start, dx, dz, limit, *, bank=False):
    x, y, z = start
    for dist in range(1, limit + 1):
        cell = (x + dist * dx, y, z + dist * dz)
        for dy in range(4):
            yield from faces(above(cell, dy))
        for a, b in CARDINALS:
            dest = cell[0] + a, y + 1, cell[2] + b
            yield above(dest, -2)
            yield from faces(dest)
            yield from faces(above(dest, 1))
            if bank:
                yield above(dest, 3)


def _transition(origin, dest):
    if dest[1] > origin[1]:
        return (*stance_cells(dest), above(origin, 2), above(origin, 3), above(dest, 2))
    if dest[1] < origin[1]:
        return (*stance_cells(dest), above(dest, 2))
    return stance_cells(dest)


def _open_transition(origin, dest, blocks, *, gravity_floor=False):
    if not footing(dest, blocks, surface=gravity_floor, gravity_cap=gravity_floor):
        return False
    if dest[1] > origin[1]:
        return (clear(blocks[above(origin, 2)]) and dry(blocks[above(origin, 3)])
                and dry(blocks[above(dest, 2)]))
    return dest[1] == origin[1] or clear(blocks[above(dest, 2)])


def remember_failure(ex, origin, step, failed):
    dest = step.dest
    runout = (2 * dest[0] - origin[0], dest[1], 2 * dest[2] - origin[2])
    cells = {*stance_cells(origin), *_transition(origin, dest), *stance_cells(runout), above(runout, 2)}
    if dest[1] > origin[1]:
        cells.update(faces(above(origin, 3)))
    if step.level_escape:
        cells.update(_level_clearance(dest))
    cells.update(p for cut in step.cuts for p in faces(cut))
    observed = read(ex, sorted(cells))
    failed[origin, dest] = {p: fingerprint(b) for p, b in observed.items() if name(b)}


def _pillar_air(block):
    return name(block) in AIR and dry(block)


def _pillar_floor(block):
    if not floor(block):
        return False
    if name(block) in _PILLAR_INTERACTIVE_SUPPORT:
        card_hit("C-1047", "交互工位可落脚但不可作为返表搭柱支撑")
        return False
    return True


def pillar_landings(ex, origin, limit, *, sky_open, state=None):
    """Yield actual side landings, not arbitrary heights in an already open sky column."""
    x, y, z = origin
    sides = tuple((x + dx, y, z + dz) for dx, dz in CARDINALS)
    if sky_open:
        # A walkable or one-step exit at the bottom is not a trapped open pit.
        near = read(ex, (above(side, h) for side in sides for h in (-1, 0, 1, 2)))
        if any(footing(above(side, h), near) for side in sides for h in (0, 1)):
            return
        # A rim must continue down to the pit wall, not be a roof over open ground.
        sides = tuple(side for side in sides if floor(near[side]))
        if not sides:
            return
    column = tuple(above(origin, h) for h in range(-1, limit + 3))
    blocks = read(ex, column)
    if not _pillar_floor(blocks[column[0]]):
        return
    first_blocked = next((p[1] for p in column[1:] if not _pillar_air(blocks[p])), y + limit + 3)
    # At the apex, the player's head briefly enters the third block above takeoff.
    limit = first_blocked - y - 3
    for h in range(max(0, limit)):
        if is_protected_cell(cell := above(origin, h)) or _blocked(state, "place", cell):
            limit = h
            break
    if limit < MIN_PILLAR_RISE:
        return
    side_blocks = read(ex, (above(side, h) for side in sides for h in range(MIN_PILLAR_RISE - 1, limit + 2)))
    for h in range(MIN_PILLAR_RISE, limit + 1):
        for side in sides:
            if footing(dest := above(side, h), side_blocks) and not _blocked(state, "move_to", dest):
                yield dest


def _pillar_dry(block, *, cap=False):
    n = name(block)
    if cap and n in _GRAVITY_CAP:
        return _dry_gravity(block)
    return (dry(block) and n not in {OCCLUDED, "unknown", "anvil", "dragon_egg", "scaffolding"}
            and not n.endswith(("_concrete_powder", "_anvil")))


def _pillar_pick_uses(stock, allowed=STONE_OR_BETTER_PICKS):
    return sum(left for kind, left in stock if left is not None and kind in allowed)


def cut_pillar_limit(state, origin, stock):
    return min(total_placeable(state) - CUT_PILLAR_RESERVE,
               _pillar_pick_uses(stock) - PICK_RESERVE, 316 - origin[1])


def _pillar_cut_blocked(cell, height, block, *, cap=False):
    if name(block) in AIR:  # The caller has already established dryness.
        return is_protected_cell(cell)
    return height < 2 or not _can_cut(cell, block, cap=cap)


def _pillar_band_stop(origin, columns, band, snapshot, *, check_caps):
    """Cut off the unsafe suffix without discarding lower verified landings."""
    # A gravity name alone cannot rule out a shallow cap; prove it in the exact pass.
    for h in band:
        if any(not _pillar_dry(block, cap=check_caps) for column in columns
               if (block := snapshot.get(above(column, h))) is not None):
            return h
        cell = above(origin, h)
        if (block := snapshot.get(cell)) is not None and _pillar_cut_blocked(cell, h, block, cap=check_caps):
            # The dry roof cell at h need not be cut for a landing at h-3.
            return h + 1
    return None


def cut_pillar_landings(ex, origin, limit, stock, *, state=None, sky_open=None):
    """Inspect the column and four walls up to the first viable rim or old tread."""
    x, y, z = origin
    sides = tuple((x + dx, y, z + dz) for dx, dz in CARDINALS)
    columns = (origin, *sides)
    support = above(origin, -1)
    blocks = mining_blocks(ex, (support,))
    if not _pillar_floor(blocks[support]):
        return
    allowed = STONE_OR_BETTER_PICKS
    cuts = 0
    cut_top = None
    for h in range(limit):
        if _blocked(state, "place", above(origin, h)):
            limit = h
            break
    check_caps = sky_open is not None
    min_rise = MIN_PILLAR_RISE if check_caps else CUT_PILLAR_MIN_RISE
    if limit < min_rise:
        return
    first_landing_h = min_rise + 3

    def observe(cells):
        missing = set(cells) - blocks.keys()
        if missing:
            blocks.update(mining_blocks(ex, missing, snapshot=snapshot))
        return blocks

    for lo in range(y // 16 * 16, y + limit + 4, 16):
        band = range(max(y, lo) - y, min(lo + 16, y + limit + 4) - y)
        # Include stateful names such as water, but keep static diggability metadata.
        snapshot = section_mining_blocks(
            ex, (above(column, h) for h in band for column in columns),
            force=False, need_props=lambda _: False,
        )
        stop = _pillar_band_stop(origin, columns, band, snapshot, check_caps=check_caps) if snapshot else None
        if stop is not None and (stop < band.stop or stop <= first_landing_h):
            card_hit("C-749", "区块段已发现搭柱阻断格，跳过其后的逐格读取")
        if stop is not None and stop <= first_landing_h:
            return
        # Names may rule out a route, but waterlogging and collision still need real properties.
        snapshot = {cell: block for cell, block in snapshot.items()
                    if "properties" in block or not WATERLOGGABLE_OR_SNOW_PROPS(name(block))}
        end = band.stop if stop is None else stop
        for start in range(band.start, end, _PILLAR_READ_LAYERS):
            hi = min(start + _PILLAR_READ_LAYERS, end)
            cells = tuple(above(column, h) for h in range(start, hi) for column in columns)
            if hi < end and any(cell not in snapshot for cell in cells):
                card_hit("C-749", "搭柱只复核当前四层，更高层按需读取")
            # Masked solids still require exact observations before passing any layer.
            blocks.update(mining_blocks(ex, cells, snapshot=snapshot))
            for h in range(start, hi):
                p = above(origin, h)
                block = blocks.get(p, {})
                if not _pillar_dry(block, cap=check_caps) or not all(
                        _pillar_dry(blocks[wall]) or (check_caps and _dry_gravity(blocks[wall])
                            and _surface_gravity_cap(observe, wall, sky_open) is not None)
                        for wall in (above(side, h) for side in sides)):
                    return
                rise = h - 3  # Last takeoff needs y+rise+2 clear; inspect one roof cell higher.
                if h >= first_landing_h and cut_top is not None:
                    if _pillar_pick_uses(stock, allowed) < max(rise, cuts) + PICK_RESERVE:
                        return
                    for side in sides:
                        dest = above(side, rise)
                        gravity = (check_caps and _dry_gravity(blocks[above(dest, -1)])
                                   and _surface_gravity_floor(observe, dest, sky_open))
                        if (not footing(dest, blocks, surface=gravity, gravity_cap=gravity)
                                or _blocked(state, "move_to", dest)):
                            continue
                        if rise < CUT_PILLAR_MIN_RISE:
                            if gravity:
                                card_hit("C-769", "已验证浅表砂砾台沿，允许较短破顶垫柱")
                            else:
                                # Don't treat a covered tread as the rim of a short cut.
                                if not check_caps or not sky_open(dest):
                                    continue
                                card_hit("C-1003", "验证非砂砾落点露天，放行三至五格破顶垫柱")
                        yield dest, cut_top
                rim = _cut_rim(observe, p, sky_open) if check_caps and name(block) not in AIR else None
                if (rim is False or (rim is not None and rim != p[1] + 1)
                        or _pillar_cut_blocked(p, h, block, cap=rim is not None)):
                    return
                if name(block) not in AIR:
                    if _blocked(state, "dig", p):
                        return
                    cuts += 1
                    cut_top = p[1]
                    if tier := required_picks_for_ore(name(block)):
                        allowed = allowed.intersection(tier)
        if stop is not None:
            return


def pillar_threat_clear(st):
    return hostile_clear(st, 8.0)


def _pillar_centered(pos, cell):
    x, _, z = center(cell)
    # Keep the swept standing box within the tested column, including status rounding.
    return abs(pos[0] - x) <= 0.15 and abs(pos[2] - z) <= 0.15


def _pillar_place_window(guard, cell, support, blocks):
    deadline = time.monotonic() + 0.85  # Bound the wait to roughly one held-jump cycle.
    while True:
        st = guard.check()
        pos = feet_pos(st)
        rise = pos[1] - cell[1]
        if (not pillar_threat_clear(st) or not _pillar_centered(pos, cell)
                or not -0.05 <= rise <= 1.5 or st.get("held_controls") or st.get("jumping") is False):
            return False
        if (st.get("on_ground") is False and rise >= 1.05
                and not overlaps_player_aabb(pos, cell)):
            return can_reach_block(guard.ex, st, support, reach=DIG_EYE_REACH, reject_waterlogged=True, cache=blocks)
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def execute_pillar(guard, origin, dest, *, cut_top=None):
    """§4.11: hold jump, place one verified pad per takeoff, then step onto the rim."""
    ex = guard.ex
    st, actual = guard.landing()
    if actual != origin or not pillar_threat_clear(st) or _blocked(guard.state, "move_to", dest):
        return st, actual
    if not _pillar_centered(feet_pos(st), origin):
        point = center(origin)
        yield from guard.flow(action("move_to", lambda: ex.move_to(
            pos=list(point), rng=0, timeout=4, retries=0, stop_on=exit_stop_on(guard.state)), point,
            state=guard.state, reason="mine_pillar_recenter"))
        st, actual = guard.landing()
        if actual != origin or not _pillar_centered(feet_pos(st), origin) or not pillar_threat_clear(st):
            return st, actual
    yield from guard.flow(_build_pillar(guard, origin, dest, cut_top=cut_top))
    st, actual = guard.landing()
    if actual == (origin[0], dest[1], origin[2]) and pillar_threat_clear(st):
        yield from _move_step(guard, actual, dest, PICK_RESERVE, clear_roof=False)
        return guard.landing()
    return st, actual


def _pillar_space(ex, cell, *, cut_column, sky_open=None):
    support = above(cell, -1)
    body = tuple(above(cell, dy) for dy in range(4))
    shell = ()
    if cut_column:
        x, y, z = cell
        shell = (above(cell, 4), *((x + dx, y + dy, z + dz) for dy in range(4) for dx, dz in CARDINALS))
    blocks = read(ex, (support, *body, *shell))
    if (is_protected_cell(cell) or not _pillar_floor(blocks[support])
            or not all(_pillar_dry(blocks[p]) or (_dry_gravity(blocks[p])
                           and _surface_gravity_cap(lambda cells: read(ex, cells), p, sky_open) is not None)
                       for p in shell)):
        return None
    return blocks


def _cut_pillar_takeoff(guard, cell, blocks, cut_top, *, bootstrap):
    ex, state = guard.ex, guard.state
    # A full jump needs y+3 clear. Bootstrap with two cuts if both are solid;
    # thereafter the previous takeoff has already cleared the lower cell.
    for dy in (2, 3):
        roof = above(cell, dy)
        if _pillar_air(blocks[roof]):
            continue
        if (dy == 2 and not bootstrap) or roof[1] > cut_top:
            return None
        if _blocked(state, "dig", roof):
            return None
        tier = required_picks_for_ore(name(blocks[roof]))
        allowed = STONE_OR_BETTER_PICKS.intersection(tier) if tier else STONE_OR_BETTER_PICKS
        state.refresh_inventory(ex.client)
        if state.inventory_dirty or _pillar_pick_uses(pick_stock(state), allowed) <= PICK_RESERVE:
            return None
        st = guard.check()
        rim = _cut_rim(lambda cells: read(ex, cells), roof, guard.sky_open, blocks=blocks)
        pos = feet_pos(st)
        if (not pillar_threat_clear(st) or not st.get("on_ground") or block_cell(pos) != cell
                or not _pillar_centered(pos, cell) or rim is False
                or (rim is not None and rim != roof[1] + 1) or not _safe_cut(ex, st, roof, blocks, rim=rim)):
            return None
        card_hit("C-577", "水砂与耐久复核通过，单列破顶后垫脚")
        if rim is not None:
            dug = yield from _clear_surface_cut(guard, cell, roof, name(blocks[roof]), reason="mine_pillar_cut")
        else:
            dug = yield from action("dig", lambda: ex.dig(
                list(roof), collect=False, stop_on=exit_stop_on(state), retries=0), roof, state=state,
                reason="mine_pillar_cut")
        if not dug:
            return None
        blocks = _pillar_space(ex, cell, cut_column=True, sky_open=guard.sky_open)
        if blocks is None or not _pillar_air(blocks[roof]):
            return None
    return blocks


def _build_pillar(guard, origin, dest, *, cut_top):
    ex, state = guard.ex, guard.state
    jumping = False
    last_cut_takeoff = max(origin[1], cut_top - 3) if cut_top is not None else origin[1] - 1
    reserve = CUT_PILLAR_RESERVE if cut_top is not None else PILLAR_RESERVE
    try:
        for y in range(origin[1], dest[1]):
            cell = origin[0], y, origin[2]
            if _blocked(state, "place", cell):
                break
            state.refresh_inventory(ex.client)
            if total_placeable(state) < dest[1] - y + reserve or (cut_top is not None and state.inventory_dirty):
                break
            if y <= last_cut_takeoff and guard.landing()[1] != cell:
                break
            blocks = _pillar_space(ex, cell, cut_column=cut_top is not None, sky_open=guard.sky_open)
            if blocks is None or not all(_pillar_air(blocks[above(cell, h)]) for h in (0, 1)):
                break
            if y <= last_cut_takeoff:
                blocks = yield from _cut_pillar_takeoff(guard, cell, blocks, cut_top, bootstrap=cell == origin)
            if blocks is None or not all(_pillar_air(blocks[above(cell, h)]) for h in (2, 3)):
                break
            if not jumping:
                jumping = True
                ex.posture(jump=True)
            if not _pillar_place_window(guard, cell, above(cell, -1), blocks):
                break
            item = pick_placeable(state)
            if cell == origin and cut_top is None:
                card_hit("C-519", "已核验腾空与干燥承重，开始在脚下垫柱返表")
            if not (yield from action(
                    "place", lambda: ex.place(item, pos=list(cell), stop_on=exit_stop_on(state), retries=0),
                    cell, state=state, reason="mine_pillar_up")):
                break
            # Past the last rock, hold jump and finish with C-519's open-column placement.
            if y < last_cut_takeoff:
                ex.posture(jump=False)
                jumping = False
    finally:
        if jumping:
            try:
                latest = state.refresh_status(ex.client, max_age_s=0)
                if latest.get("ready") and latest.get("alive") and state.world_scope() == guard.scope[0]:
                    ex.posture(jump=False)
            except (ApiError, Replan):
                pass  # Session recovery owns posture if the gateway is no longer reachable.


def _blocked(state, op, cell):
    if state is None or not cell_action_blocked(state, op, cell):
        return False
    card_hit("C-783", f"短阶返表跳过退避中的 {op} 格 {cell}")
    return True


def _step_blocked(state, step):
    return (_blocked(state, "move_to", step.dest)
            or (step.pad is not None and _blocked(state, "place", step.pad))
            or any(_blocked(state, "dig", p) for p in step.cuts))


class StepSearch:
    """One read snapshot for planning; movement revalidates each individual edge."""

    def __init__(self, ex, known, walked, failed, reserved, pad_count, *, state=None, sky_open=None, section_only=None):
        self.state = state
        self.ex, self.known, self.walked = ex, known, walked
        self.failed, self.reserved, self.pad_count = failed, reserved, pad_count
        self.blocks = {}
        self._section_only = section_only is not None
        self._bypass_snapshot = section_only
        self.failed_open: set[tuple[Cell, Cell]] = set()
        sky = {}

        def open_once(cell):
            if cell not in sky:
                sky[cell] = sky_open(cell)
            return sky[cell]

        self.sky_open = open_once if sky_open is not None else None

    def read(self, cells, *, snapshot=None):
        missing = sorted(set(cells) - self.blocks.keys())
        if missing:
            if self._section_only:
                # Missing sections/state stay unknown, never trigger a remote point sweep.
                self.blocks.update((p, self._bypass_snapshot.get(p) or {}) for p in missing)
                return self.blocks
            if snapshot is None:
                snapshot = self._bypass_snapshot
            self.blocks.update(read(self.ex, missing, snapshot=snapshot))
        return self.blocks

    def allows(self, origin, step):
        if _step_blocked(self.state, step):
            return False
        edge = origin, step.dest
        if edge not in self.failed:
            return True
        if self._section_only:
            return False  # A speculative snapshot cannot invalidate a witnessed failure.
        old = self.failed[edge]
        blocks = self.read(old)
        if not complete(old, blocks) or all(value == fingerprint(blocks[p]) for p, value in old.items()):
            return False
        del self.failed[edge]
        return True

    def _gravity_floor(self, cell, blocks):
        return (_dry_gravity(blocks[above(cell, -1)])
                and _surface_gravity_floor(self.read, cell, self.sky_open))

    def _cuttable(self, origin, p, *, snapshot=None):
        if not _can_cut(p, self.blocks[p], cap=self.sky_open is not None, geometry=self._section_only):
            return False
        blocks = self.read(faces(p), snapshot=snapshot)
        rim = _cut_rim(self.read, p, self.sky_open)
        return (rim is not False and _can_cut(p, blocks[p], cap=rim is not None, geometry=self._section_only)
                and (rim is None or p[::2] != origin[::2] or rim == p[1] + 1)
                and _cut_faces_dry(blocks, p, rim))

    def _open_paths(self, start, *, max_hops, min_y, new_descents=False, avoid=None):
        pending = deque([(start, ())])
        seen = {start}
        if avoid is not None:
            seen.add(avoid)
        while pending:
            cell, path = pending.popleft()
            if path:
                yield cell, path
            if len(path) == max_hops:
                continue
            x, y, z = cell
            neighbors = ((x + dx, y + dy, z + dz) for dy in (1, 0, -1) for dx, dz in CARDINALS
                         if y + dy >= min_y)
            candidates = sorted((p for p in neighbors if p not in seen and (
                p[1] >= y or new_descents or p in self.known or p in self.walked
            )), key=lambda p: (p[1] <= y, p not in self.known, p[1] < y))
            blocks = self.read(p for dest in candidates for p in _transition(cell, dest))
            for dest in candidates:
                if len(seen) >= 32:
                    break
                if not _open_transition(cell, dest, blocks,
                                        gravity_floor=intact_gravity_footing(self.read, dest, blocks)):
                    continue
                step = Step(dest)
                if not self.allows(cell, step):
                    self.failed_open.add((cell, dest))
                    continue
                seen.add(dest)
                pending.append((dest, (*path, step)))

    def _known_ascent(self, start):
        """Find a short straight run of known, jump-ready treads."""
        x, y, z = start
        best = ()
        for dx, dz in CARDINALS:
            edges = []
            origin = start
            for rise in range(1, _MAX_ASCENT_RUN + 1):
                dest = (x + rise * dx, y + rise, z + rise * dz)
                if dest not in self.known and dest not in self.walked:
                    break
                edges.append((origin, dest))
                origin = dest
            if len(edges) < _MIN_ASCENT_RUN or len(edges) <= len(best):
                continue
            blocks = self.read(p for origin, dest in edges for p in _transition(origin, dest))
            run = []
            for origin, dest in edges:
                if not (_open_transition(origin, dest, blocks) and clear(blocks[above(origin, 3)])
                        and self.allows(origin, step := Step(dest))):
                    break
                run.append(step)
            if len(run) >= _MIN_ASCENT_RUN and len(run) > len(best):
                best = tuple(run)
        return best

    def open_route(self, start, *, reconnect=False, worksite=None, batch=True, surface_exit=None):
        """Return (route, worksite, batched), preferring a proven exit when requested."""
        if surface_exit is not None:
            for cell, path in self._open_paths(start, max_hops=8, min_y=start[1] - 1, new_descents=True):
                if surface_exit(cell):
                    card_hit("C-1075", "无镐从有承重砂砾的棚檐沿干路绕至露天")
                    return path, None, False
        if batch and not reconnect and (run := self._known_ascent(start)):
            return run, None, True
        for cell, path in self._open_paths(start, max_hops=12 if reconnect else 4, min_y=start[1] - 1):
            if cell[1] > start[1] and (not reconnect or cell in self.known):
                return path, None, False
            if worksite is not None and (job := worksite(cell)) is not None:
                return path, job, False
        return (), None, False

    def adjacent_pillar_route(self, start, viable):
        """Find a verified one-step approach off an excluded pillar takeoff."""
        support = above(start, -1)
        if (not _blocked(self.state, "place", start)
                and name(self.read((support,))[support]) not in _PILLAR_INTERACTIVE_SUPPORT):
            return ()
        for cell, path in self._open_paths(start, max_hops=1, min_y=start[1] - 1, new_descents=True):
            if viable(cell):
                card_hit("C-1047", "原柱起跳位不可用，沿核验短步切到相邻可搭柱列")
                return path
        return ()

    def relocate_for_stairs(self, start, stock, tried, *, max_hops=6, min_y):
        """Return a dry approach and its first buildable tread as one route."""
        for cell, path in self._open_paths(start, max_hops=max_hops, min_y=min_y, new_descents=True):
            if cell[1] > start[1] or cell in tried:
                continue
            visited = {start, *(hop.dest for hop in path)}
            for step in self.new_stairs(cell, stock):
                if step.dest not in visited and (not step.hard or capable_picks(stock, step.hard)):
                    return (*path, step)
        return ()

    def bypass_for_stairs(self, start, stock, tried, *, entries=(), extended_hops=RIVER_BYPASS_HOPS):
        """Prefer a short stair, then a riverbank stair, then one dry level segment."""
        x, y, z = start
        if has_mining_view(self.ex):
            # Prefetch each section once for the corridors and their possible exit treads.
            # Unrepresented cells are read on demand, not treated as safe solid blocks.
            probes = {p for dx, dz in CARDINALS for p in _bypass_probes(start, dx, dz, LEVEL_BYPASS_HOPS)}
            self._bypass_snapshot = _section_blocks(self.ex, sorted(probes - self.blocks.keys()))
        sturdy = tuple((kind, left) for kind, left in stock
                       if kind in STONE_OR_BETTER_PICKS and left is not None and left >= _LEVEL_ESCAPE_PICK)
        best = ()
        escapes = []
        long_directions = []
        for dx, dz in CARDINALS:
            approach = []
            hard = ()
            cutting = False
            origin = start
            limit = len(best) - 2 if best else LEVEL_BYPASS_HOPS
            for dist in range(1, limit + 1):
                cell = x + dist * dx, y, z + dist * dz
                step = self._level_step(origin, cell)
                if step is None:
                    break
                approach.append(step)
                hard += step.hard
                cutting |= bool(step.cuts)
                if hard and not capable_picks(stock, hard):
                    break
                origin = cell
                if dist == LEVEL_BYPASS_HOPS:
                    long_directions.append((dx, dz))
                if cell in tried or not cutting:
                    continue
                if (not best and dist == _LEVEL_ESCAPE_HOPS and cell not in self.walked
                        and sturdy and capable_picks(sturdy, hard)):
                    rank = (sum(hop.dest in self.walked for hop in approach),
                            min((abs(cell[0] - a) + abs(cell[2] - b) for a, b in entries), default=0))
                    escapes.append((rank, tuple(approach)))
                visited = {start, *(hop.dest for hop in approach)}
                for stair in self.new_stairs(cell, stock):
                    if above(stair.dest, -1) not in visited and capable_picks(stock, (*hard, *stair.hard)):
                        best = (*approach, stair)
                        break
                else:
                    continue
                break
            if len(best) == 2:
                break
        if best:
            return best
        if (long_directions and extended_hops > LEVEL_BYPASS_HOPS and y >= _RIVER_BYPASS_MIN_Y and sturdy
                and self._bypass_snapshot is not None
                and any(p[1] >= y + 2 and matches_fluid(block, WATER_BLOCKS) for p, block in self.blocks.items())):
            route = self._river_bypass(start, sturdy, tried, entries, long_directions,
                                       min(extended_hops, RIVER_BYPASS_HOPS))
            if route:
                card_hit("C-888", "八格内无安全升阶，沿区块段核验的河底平巷换至干燥升阶点")
                return route
        for _, segment in sorted(escapes, key=lambda candidate: candidate[0]):
            clearance = (_level_clearance(hop.dest) for hop in segment)
            if all(_safe_level(cells, self.read(cells)) for cells in clearance):
                return tuple(Step(hop.dest, hop.cuts, hard=hop.hard, level_escape=True) for hop in segment)
        return ()

    def _river_bypass(self, start, stock, tried, entries, directions, limit):
        x, y, z = start
        if entries:
            entry_x, entry_z = min(entries, key=lambda p: (abs(p[0] - x) + abs(p[1] - z), p))
            directions.sort(key=lambda d: d[0] * (x - entry_x) + d[1] * (z - entry_z))
        for dx, dz in directions:
            probes = set(_bypass_probes(start, dx, dz, limit, bank=True))
            seen = {p: block for p in probes if (block := self.blocks.get(p) or self._bypass_snapshot.get(p))}
            snapshot = _section_blocks(self.ex, sorted(probes - seen.keys()), solid_only=probes)
            snapshot.update(seen)
            search = StepSearch(self.ex, self.known, self.walked, self.failed, self.reserved, self.pad_count,
                                state=self.state, section_only=snapshot)
            origin, approach, hard = start, [], ()
            visited = {start}
            for dist in range(1, limit + 1):
                cell = (x + dx * dist, y, z + dz * dist)
                hop = search._level_step(origin, cell)
                if hop is None:
                    break
                hard += hop.hard
                if hard and not capable_picks(stock, hard):
                    break
                approach.append(hop)
                visited.add(cell)
                origin = cell
                if dist <= LEVEL_BYPASS_HOPS or cell in tried:
                    continue
                for stair in search.new_stairs(cell, stock):
                    if above(stair.dest, -1) in visited or not capable_picks(stock, (*hard, *stair.hard)):
                        continue
                    # An opaque marker can guide a tunnel, but is not evidence of a dry bank.
                    cap = (above(cell, 3), above(cell, 4), above(stair.dest, 2), above(stair.dest, 3))
                    blocks = search.read(cap)
                    if all(_stable_roof(blocks[p]) for p in cap):
                        return (*approach, stair)
        return ()

    def surface_breach(self, origin, stock):
        # Open the next takeoff column from the side, never drop the cap onto the miner.
        x, y, z = origin
        for dx, dz in CARDINALS:
            step = self._level_step(origin, (x + dx, y, z + dz), breach=True)
            if step and capable_picks(stock, step.hard):
                return (step,)
        return ()

    def _level_step(self, origin, dest, *, breach=False):
        base, feet, head = stance_cells(dest)
        blocks = self.read((base, feet, head))
        if not (floor(blocks[base]) or self._section_only and name(blocks[base]) == OCCLUDED):
            return None
        cuts = tuple(p for p in (feet, head) if not clear(blocks[p]))
        if breach:
            roof = above(head, 1)
            self.read((roof,))
            rim = _cut_rim(self.read, roof, self.sky_open)
            if clear(blocks[roof]) or rim is None or rim is False:
                return None
            cuts += (roof,)
        if any(not self._cuttable(origin, p) or (
                not self._section_only and not _stable_roof(blocks[above(p, 1)], cap=True)) for p in cuts):
            return None
        if self._section_only:
            # Opaque rock only predicts geometry. execute_step checks actual support, roof and walls.
            clearance = _level_clearance(dest)
            if not _safe_level(clearance, self.read(clearance), geometry=True):
                return None
        hard = tuple(name(blocks[p]) for p in cuts if name(blocks[p]) not in _NO_PICK)
        step = Step(dest, cuts, hard=hard, level_escape=self._section_only)
        return step if self.allows(origin, step) else None

    def with_takeoff_roof(self, origin, step, stock):
        if step.dest[1] <= origin[1]:
            return step
        roof = above(origin, 3)
        block = self.read((roof,))[roof]
        if clear(block) or not dry(block) or not _can_cut(roof, block):
            return step
        if _blocked(self.state, "dig", roof):
            return step
        rock = name(block)
        hard = step.hard if rock in _SOFT else (*step.hard, rock)
        if hard and not capable_picks(stock, hard):
            return step
        checks = faces(roof)
        blocks = self.read(checks)
        if not all(dry(blocks[p]) for p in checks):
            return step
        # The lower takeoff space, if blocked, must be cut before this roof.
        return Step(step.dest, (*step.cuts, roof), step.pad, hard)

    def new_stairs(self, origin, stock):
        x, y, z = origin
        candidates = []
        transitions = [(x + dx, y + 1, z + dz) for dx, dz in CARDINALS]
        snapshot = None
        if self._bypass_snapshot is None and has_mining_view(self.ex):
            probes = {p for dest in transitions for p in (*_transition(origin, dest), above(dest, -2))}
            snapshot = _section_blocks(self.ex, sorted(probes - self.blocks.keys()))
            if snapshot:
                card_hit("C-572", "短阶规划采用区段快照，按有效期和挖放失效刷新")
        for dest in transitions:
            pad, feet, head = stance_cells(dest)
            takeoff = above(origin, 2)
            blocks = self.read((*_transition(origin, dest), above(pad, -1)), snapshot=snapshot)
            if not dry(blocks[above(origin, 3)]):
                continue
            if not dry(blocks[above(dest, 2)]) and not (
                    not clear(blocks[head]) and _dry_gravity(blocks[above(dest, 2)])):
                continue
            cuts = tuple(p for p in (takeoff, feet, head) if not clear(blocks[p]))
            # Trimming the top of a proven two-layer cap can expose its lower layer as a tread.
            if floor(blocks[pad]) or self._gravity_floor(dest, blocks) or (
                    _dry_gravity(blocks[pad]) and _dry_gravity(blocks[feet])
                    and _surface_gravity_floor(self.read, dest, self.sky_open, rim_y=dest[1] + 1)):
                pad = None
            elif (not self.pad_count or (pad[0], pad[2]) in self.reserved or is_protected_cell(pad)
                  or name(blocks[pad]) not in AIR or not floor(blocks[above(pad, -1)])):
                continue
            faces_snapshot = None
            if cuts and self._bypass_snapshot is None and has_mining_view(self.ex):
                probes = {face for p in cuts for face in faces(p)}
                faces_snapshot = _section_blocks(self.ex, sorted(probes - self.blocks.keys()))
            if any(not self._cuttable(origin, p, snapshot=faces_snapshot) for p in cuts):
                continue
            hard = tuple(name(blocks[p]) for p in cuts if name(blocks[p]) not in _NO_PICK)
            step = self.with_takeoff_roof(origin, Step(dest, cuts, pad, hard), stock)
            if (step.cuts or step.pad) and self.allows(origin, step):
                candidates.append(step)
        return sorted(candidates, key=lambda s: (len(s.hard), len(s.cuts) + bool(s.pad), s.dest not in self.known))

    def last_links(self, origin, stairs):
        """One supported tread or a flat doorway, never a newly placed pad."""
        x, y, z = origin
        for dx, dz in CARDINALS:
            step = self._level_step(origin, (x + dx, y, z + dz))
            if step and step.hard and all(n in LAST_LINK_ROCK for n in step.hard):
                yield step
        for step in stairs:
            if (step.pad is None and 0 < len(step.hard) <= LAST_LINK_MAX_ROCK
                    and all(n in LAST_LINK_ROCK for n in step.hard)):
                yield step


def action(op, call, pos, *, state=None, reason="mine_surface_tread", allow_no_drops=False, recover_unconfirmed=None):
    block_on = mine_return._STEP_PLACE_BLOCK_ON if op == "place" else ()
    try:
        result = call() if state is None else attempt_cell_action(state, op, pos, call, block_on=block_on)
    except (ApiError, Replan) as err:
        code, _ = failure(err)
        if mine_return._is_preemption(err) or (code not in _STEP_ERRORS and code not in block_on):
            raise
        if code in block_on:
            if reason == "mine_pillar_up":
                card_hit("C-1047", f"搭柱放置遇到 {code}，立即退避该格并交回返表规划")
            else:
                card_hit("C-1050", f"返表放置遇到 {code}，向调用方返回失败：{reason}")
        yield rec(op, pos=list(pos), error_code=code, reason=reason)
        if code == "dig_unconfirmed" and recover_unconfirmed is not None:
            return (yield from recover_unconfirmed())
        return False
    yield rec(op, result, pos=list(pos), reason=reason)
    return not (result.get("interrupted_by")
                or (op == "dig" and result.get("warning") and bare(result.get("dug")) not in _SOFT
                    and not (allow_no_drops and bare(result.get("dug")) in LAST_LINK_ROCK)))


def _inward_recenter(ex, pos, origin, dest):
    """Recover from an already-overlapped edge without crossing into that column."""
    point = center(origin)
    dx, dz, dist = nav_control._unit(pos, point)
    if dist <= 0.15 or nav_control._rise_direction(ex, point, dest) is None:
        return None
    y = origin[1]
    cols = nav_control._sweep(pos, dx, dz, dist)
    blocks = read(ex, tuple((x, h, z) for x, z in sorted(cols) for h in (y - 1, y, y + 1)))
    if not footing(origin, blocks):
        return None
    # Moving to this cell's center can only shrink overlap with outside columns.
    for x, z in cols:
        if (x, z) != (origin[0], origin[2]):
            support, feet, head = (blocks[x, h, z] for h in (y - 1, y, y + 1))
            if not ((floor(support) or clear(support)) and clear(feet) and clear(head)):
                return None
    return point


def _safe_cut(ex, st, cell, blocks, *, rim=None):
    return (_can_cut(cell, blocks[cell], cap=rim is not None) and _cut_faces_dry(blocks, cell, rim)
            and can_reach_block(ex, st, cell, reach=DIG_EYE_REACH, reject_waterlogged=True, cache=blocks))


def _falling_in_column(ex, cell):
    entities = ex.client.get_entities(radius=8, types=["falling_block"]).get("entities") or ()
    return any(e.get("pos") is None or block_cell(e["pos"])[::2] == cell[::2] for e in entities)


def _clear_surface_cut(guard, origin, p, expected, *, reason):
    ex, state = guard.ex, guard.state

    def observe(cells):
        return read(ex, cells, force=True)

    def cut(target):
        return action("dig", lambda: ex.dig(list(target), collect=False, stop_on=exit_stop_on(state), retries=0),
                      target, state=state, reason=reason)

    st, current = guard.landing()
    rim = _cut_rim(observe, p, guard.sky_open)
    if current != origin or rim is None or rim is False or _blocked(state, "dig", p):
        return False
    remaining = rim - p[1] - 1
    if remaining and p[::2] in nav_control._sweep(feet_pos(st)):
        return False
    cap = tuple(above(p, dy) for dy in range(rim - p[1]))
    if any(is_protected_cell(cell) for cell in cap):
        return False
    column = tuple(above(p, y - p[1]) for y in range(min(origin[1], p[1]) - 1, rim))
    blocks = observe({*column, *faces(p)})
    if name(blocks[p]) != expected or not _safe_cut(ex, st, p, blocks, rim=rim):
        return False
    # Only let the cap fall into a bounded side pocket with a real floor.
    for i in range(column.index(p) - 1, -1, -1):
        if not _pillar_air(blocks[column[i]]):
            break
    if not floor(blocks[column[i]]) and not (
            not remaining and column[i] == above(p, -1) and _dry_gravity(blocks[column[i]])
            and _surface_gravity_floor(observe, p, guard.sky_open, rim_y=rim)):
        return False
    shaft = column[i + 1:]
    if remaining:
        envelope = observe({face for cell in shaft for face in faces(cell)})
        if not all(_cut_faces_dry(envelope, cell, rim) for cell in shaft):
            return False
    guard.breach_rims[p[::2]] = max(rim, guard.breach_rims.get(p[::2], rim))
    card_hit("C-769", "干燥浅表砂砾已复核，从安全站位破顶")
    dug = yield from cut(p)
    if remaining:
        # A dig receipt only confirms the broken cell (§4.2), not the settling column.
        for delay in (0.1, 0.15, 0.2, 0.25, 0.4):
            time.sleep(delay)
            guard.check()
            if _falling_in_column(ex, p):
                continue
            blocks = observe(shaft)
            if (all(_dry_gravity(blocks.get(cell, {})) for cell in shaft[:remaining])
                    and all(_pillar_air(blocks.get(cell, {})) for cell in shaft[remaining:])):
                break
        else:
            raise Replan("浅表砂砾尚未确认落稳，不进入落砂列")
        for cell in reversed(shaft[:remaining]):
            st, current = guard.landing()
            blocks = observe(faces(cell))
            if (current != origin or _blocked(state, "dig", cell) or not _dry_gravity(blocks[cell])
                    or not _pillar_air(blocks[above(cell, 1)]) or not _safe_cut(ex, st, cell, blocks, rim=rim)):
                return False
            card_hit("C-769", "从侧面自上而下清除已落稳的砂砾")
            if not (yield from cut(cell)):
                return False
    blocks = observe(shaft)
    if all(_pillar_air(blocks.get(cell, {})) for cell in shaft):
        return True
    if not dug:
        raise Replan("浅表砂砾开挖未确认，重新核验落砂")
    return False


def _clear_takeoff_roof(guard, st, origin, reserve):
    ex, state = guard.ex, guard.state
    roof = above(origin, 3)
    blocks = read(ex, faces(roof))
    if not _safe_cut(ex, st, roof, blocks) or _blocked(state, "dig", roof):
        return False
    rock = name(blocks[roof])
    if rock not in _SOFT:
        allowed = capable_picks(pick_stock(state), (rock,), reserve=reserve)
        if not allowed:
            return False
        yield from guard.flow(prepare_mining_pick(ex, state, allowed=allowed, stop_on=lambda: exit_stop_on(state)))
        st, cell = guard.landing()
        blocks = read(ex, faces(roof))
        if (cell != origin or name(blocks[roof]) != rock or not harvestable(ex, roof, blocks[roof])
                or not _safe_cut(ex, st, roof, blocks)):
            return False
    card_hit("C-105", "登阶未落地，清理已核验干燥起跳顶板")
    dug = yield from guard.flow(action(
        "dig", lambda: ex.dig(list(roof), collect=False, stop_on=exit_stop_on(state), retries=0), roof, state=state))
    state.refresh_inventory(ex.client)
    return dug and clear(read(ex, (roof,))[roof])


def _move_step(guard, origin, dest, reserve, *, clear_roof=True):
    ex, state = guard.ex, guard.state
    if _blocked(state, "move_to", dest):
        return None
    ascent = dest[1] > origin[1]
    direction = dest[0] - origin[0], dest[2] - origin[2]
    point, checks = center(dest), _transition(origin, dest)
    can_pulse = nav_control.available(ex)
    drifting = can_pulse and not ascent and (state.st.get("speed") or 0) > 0.1
    margins = ()
    if can_pulse and not ascent and not drifting:
        # Overshoot and lateral drift both matter; the origin is not an exposed edge.
        margins = tuple(stance_cells((dest[0] + dx, dest[1], dest[2] + dz))
                        for dx, dz in CARDINALS if (dx, dz) != (-direction[0], -direction[1]))

    def transition_open(blocks, *, start=origin):
        gravity = intact_gravity_footing(lambda cells: read(ex, cells, force=True), dest, blocks)
        return (_open_transition(start, dest, blocks, gravity_floor=gravity)
                and (dest[::2] not in guard.breach_rims or not _falling_in_column(ex, dest)))

    blocks = read(ex, (*checks, *(p for margin in margins for p in margin)))
    if not transition_open(blocks):
        return None
    if drifting or any(not floor(blocks[base]) and is_clear_space(blocks[feet]) and is_clear_space(blocks[head])
                       for base, feet, head in margins):
        card_hit("C-452", "平步或下行临近落差或仍有横向速度，改用精确落格")
        can_pulse = False

    def move_exact(target, *, reason="mine_surface_tread"):
        yield from guard.flow(action("move_to", lambda: ex.move_to(
            pos=list(target), rng=0, timeout=4, retries=0, stop_on=exit_stop_on(state)), target,
            state=state, reason=reason))
        return guard.landing()

    def finish_displaced_step(st, actual):
        if actual[1] != dest[1] or abs(actual[0] - dest[0]) + abs(actual[2] - dest[2]) != 1:
            return actual
        # landing() already confirmed support, possibly from the edge of the
        # target tread. Only finish if the walk stays within these two columns.
        pos = feet_pos(st)
        if not nav_control._sweep(pos, *nav_control._unit(pos, point)) <= {actual[::2], dest[::2]}:
            return actual
        if not transition_open(read(ex, _transition(actual, dest), force=True), start=actual):
            return actual
        card_hit("C-1190", "短控落在目标同高邻格，复核净空承重后精确踏入")
        return (yield from move_exact(point))[1]

    def pulse():
        def stop_on():
            return exit_stop_on(state)

        flow = (nav_control.control_climb_stair(ex, state, direction, start_cell=origin, stop_on=stop_on) if ascent
                else nav_control.control_step_to(ex, state, point, max_steps=1, stop_on=stop_on))
        try:
            yield from guard.flow(flow)
        except (ApiError, Replan) as err:
            if failure(err)[0] not in MOVE_ERRORS or mine_return._is_preemption(err):
                raise

    if can_pulse:
        yield from pulse()
        st, actual = guard.landing()
        if actual != origin:
            return (yield from finish_displaced_step(st, actual))
        if ascent:
            pos = feet_pos(st)
            takeoff = nav_control.stair_recenter_target(ex, pos, dest)
            if takeoff is None and (takeoff := _inward_recenter(ex, pos, origin, dest)) is not None:
                card_hit("C-105", "从悬空侧边向当前承重格回中")
            if takeoff is not None and not _blocked(state, "move_to", takeoff):
                card_hit("C-105", "短控未登阶，从同格回中后复试")
                st, actual = yield from move_exact(takeoff, reason="mine_tread_recenter")
                if actual != origin:
                    return actual
                if math.dist(feet_pos(st), takeoff) > 0.15:
                    return origin
                if transition_open(read(ex, checks)):
                    yield from pulse()
                    st, actual = guard.landing()
                    if actual != origin:
                        return (yield from finish_displaced_step(st, actual))
            if clear_roof and (yield from _clear_takeoff_roof(guard, st, origin, reserve)):
                retry = transition_open(read(ex, checks))
                if retry:
                    yield from pulse()
                st, actual = guard.landing()
                if actual != origin:
                    return (yield from finish_displaced_step(st, actual)) if retry else actual
            pos, takeoff = feet_pos(st), center(origin)
            if math.dist(pos, takeoff) > 0.15 and nav_control._rise_direction(ex, pos, dest) is None:
                # A rejected pulse envelope doesn't rule out walking inward
                # on solid footing, then pathfinding just the verified tread.
                footing_cells = stance_cells(origin)
                blocks = read(ex, (*footing_cells, *checks), force=True)
                if (_blocked(state, "move_to", takeoff) or not footing(origin, blocks)
                        or not transition_open(blocks)):
                    return origin
                card_hit("C-1190", "偏心短控被拒，从干燥实底回中后改走精确登阶")
                st, actual = yield from move_exact(takeoff, reason="mine_tread_recenter")
                if actual != origin:
                    return actual
                if (math.dist(feet_pos(st), takeoff) > 0.15
                        or not transition_open(read(ex, checks, force=True))):
                    return origin
                return (yield from move_exact(point))[1]
        if not transition_open(read(ex, checks)):
            return origin
        card_hit("C-105", "短控后仍在起步格，改用精确短程寻路")
    return (yield from move_exact(point))[1]


def execute_run(guard, origin, run):
    st, actual = guard.landing()
    if actual != origin or st.get("in_vehicle"):
        return st, actual
    point = center(run[-1].dest)

    def move():
        card_hit("C-453", "一次短程寻路批走已核验的连续上行阶梯")
        return guard.ex.move_to(pos=list(point), rng=0.4, timeout=10, retries=0, stop_on=exit_stop_on(guard.state))

    yield from guard.flow(action("move_to", move, point, state=guard.state, reason="mine_surface_stair_run"))
    return guard.landing()


def _recover_step_dig(guard, origin, p, expected, *, support, retry):
    """Adopt a late update or re-center before a single retry (§4.1–4.2)."""
    ex = guard.ex
    point = list(center(origin))

    def stance():
        st = guard.check()
        if (st.get("on_ground") is not True or block_cell(st["pos"]) != origin
                or st.get("jumping") or st.get("held_controls")
                or not footing(origin, read(ex, stance_cells(origin), force=True))):
            raise Replan("返表凿阶未确认，原脚格不适合回中")
        return st

    guard.check()
    try:
        block = get_block_snapshot(ex.client, list(p), force=True)
    except ApiError as err:
        if err.code != "not_loaded":
            raise
        raise Replan("返表凿阶未确认，目标区块未加载") from err
    if not clear(block) and name(block) == expected:
        time.sleep(0.2)
        stance()
        checks = (*faces(p), *support)
        blocks = read(ex, checks, force=True)
        block = blocks[p]
        if name(block) == expected and _can_cut(p, block):
            if _blocked(guard.state, "dig", p) or _blocked(guard.state, "move_to", point):
                return False
            guard.check()
            card_hit("C-576", "返表凿阶未确认且目标仍在，先回原脚格中心")
            yield from recenter_for_dig(ex, point, stop_on=exit_stop_on(guard.state))
            st = stance()
            if math.dist(feet_pos(st), point) > 0.15:
                raise Replan("返表凿阶回中未确认落点")
            blocks = read(ex, checks, force=True)
            block = blocks[p]
            if (name(block) == expected and _safe_cut(ex, st, p, blocks)
                    and (not support or floor(blocks[support[0]]) and _stable_roof(blocks[above(p, 1)]))):
                guard.check()
                card_hit("C-516", "凿阶未确认，原站位复核后仅补挖一次")
                return (yield from retry())
    if clear(block):
        if has_mining_view(ex):
            # A section sampled before the late confirmation may still contain the cut.
            ex.client.invalidate_block_cache(p)
        guard.unconfirmed_tread_digs = 0
        card_hit("C-516", "凿阶未确认后复查已净空，继续登阶")
        return True
    raise Replan("返表凿阶未确认，目标或支撑已变化，重新观察")


def execute_step(guard, origin, step, reserved, *, reserve=PICK_RESERVE, last_link=False):
    ex, state = guard.ex, guard.state
    dest = step.dest
    if _step_blocked(state, step):
        return origin, "短阶需要的挖放或移动格仍在退避"
    if step.level_escape:
        checks = _level_clearance(dest)
        if not _safe_level(checks, read(ex, checks)):
            return origin, "平挖脱顶的承重、侧壁或顶板已变化"
    if last_link:
        rock_left = LAST_LINK_MAX_ROCK
    elif step.hard:
        allowed = capable_picks(pick_stock(state), step.hard, reserve=reserve)
        if not allowed:
            return origin, "整阶所需硬块超出余镐预算"
        yield from guard.flow(prepare_mining_pick(ex, state, allowed=allowed, stop_on=lambda: exit_stop_on(state)))
    for index, p in enumerate(step.cuts):
        st, current = guard.landing()
        if current != origin:
            return current, "凿阶前脚格变化"
        support = (above(dest, -1),) if last_link or dest[1] == origin[1] else ()
        blocks = read(ex, sorted({*support, *(face for cut in step.cuts[index:] for face in faces(cut))}))
        if support and (not floor(blocks[support[0]]) or any(
                not _stable_roof(blocks[above(cut, 1)], cap=not last_link) for cut in step.cuts[index:])):
            return origin, "回连落脚或顶板不稳定"
        if clear(blocks[p]):
            continue
        n = name(blocks[p])
        rim = _cut_rim(lambda cells: read(ex, cells), p, None if last_link else guard.sky_open, blocks=blocks)
        if rim is False or not _safe_cut(ex, st, p, blocks, rim=rim):
            return origin, "凿阶净空不安全"
        if n not in _NO_PICK:
            hard = tuple(name(blocks[c]) for c in step.cuts[index:]
                         if not clear(blocks[c]) and name(blocks[c]) not in _NO_PICK)
            if last_link:
                if len(hard) > rock_left or any(kind not in LAST_LINK_ROCK for kind in hard):
                    return origin, "紧急回连的硬岩已超出核验预算"
                if allowed := capable_picks(pick_stock(state), (n,), reserve=0):
                    yield from guard.flow(prepare_mining_pick(
                        ex, state, allowed=allowed, stop_on=lambda: exit_stop_on(state)))
                    st, current = guard.landing()
                    blocks = read(ex, (*faces(p), *support))
                    if (current != origin or name(blocks[p]) != n or not floor(blocks[support[0]])
                            or not _stable_roof(blocks[above(p, 1)]) or not _safe_cut(ex, st, p, blocks)):
                        return current, "紧急回连的站位或岩壁已变化"
                rock_left -= 1
            elif not capable_picks(pick_stock(state), hard, reserve=reserve) or not harvestable(ex, p, blocks[p]):
                return origin, "采掘条件变化或剩余硬块超出余镐预算"
        if last_link and n not in _SOFT:
            card_hit("C-474", "仅破开通往已核验矿道或工位的最后一阶硬岩")
        if not last_link and dest[1] > origin[1] and p == above(origin, 3):
            card_hit("C-453", "起跳前预清已核验干燥且余镐足够的顶板")
        reason = "mine_exit_last_link" if last_link else "mine_surface_tread"
        if rim is not None:
            dug = yield from guard.flow(_clear_surface_cut(guard, origin, p, n, reason=reason))
            state.refresh_inventory(ex.client)
            if not dug:
                return guard.landing()[1], "浅表砂砾未确认净空"
            continue

        def retry():
            return action("dig", lambda: ex.dig(list(p), collect=False, stop_on=exit_stop_on(state), retries=0),
                          p, state=state, reason=reason, allow_no_drops=last_link)

        dug = yield from guard.flow(action(
            "dig", lambda: ex.dig(list(p), collect=False, stop_on=exit_stop_on(state), retries=0), p,
            state=state, reason=reason, allow_no_drops=last_link,
            recover_unconfirmed=lambda: _recover_step_dig(guard, origin, p, n, support=support, retry=retry)))
        if last_link:
            dug = dug and clear(read(ex, (p,))[p])
        state.refresh_inventory(ex.client)
        if not dug:
            return guard.landing()[1], "凿阶未确认"
    st, current = guard.landing()
    if current != origin:
        return current, "上阶前脚格变化"
    if pad := step.pad:
        cells = (pad, above(pad, -1), dest, above(dest, 1), above(origin, 2))
        blocks = read(ex, cells)
        if (name(blocks[pad]) not in AIR or not dry(blocks[pad]) or not floor(blocks[cells[1]])
                or not all(clear(blocks[p]) for p in cells[2:]) or (pad[0], pad[2]) in reserved
                or is_protected_cell(pad) or overlaps_player_aabb(st["pos"], pad)
                or not can_reach_block(ex, st, pad, reach=DIG_EYE_REACH, reject_waterlogged=True, cache=blocks)
                or not (item := pick_placeable(state))):
            return origin, "无安全垫脚"
        if not (yield from guard.flow(action(
                "place", lambda: ex.place(item, pos=list(pad), stop_on=exit_stop_on(state), retries=0), pad,
                state=state))):
            return guard.landing()[1], "垫脚未确认"
        if (current := guard.landing()[1]) != origin:
            return current, "垫脚后脚格变化"
    actual = yield from _move_step(guard, origin, dest, reserve, clear_roof=not last_link)
    if actual is None:
        return origin, "短阶承重或净空变化"
    return actual, None if actual == dest else "短阶未登上"
