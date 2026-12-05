"""C-1508: one verified diamond-layer camp so a trip stops restarting from the surface.

The camp is a dry 1x2 tread under a solid roof, registered once the bot first
reaches Y<=0 in its own shaft. Its walked staircase route is kept in the memo so
later `mine_diamond` trips (and night entry) can follow the same shaft instead of
cutting a fresh one. From the camp the bot extends a 1x2 level tunnel toward the
nearest recorded diamond; at night or low HP it keeps working there.

Read-only checks accept only observed block names. Cutting reuses
`mine_shaft.horizontal_step`, which owns reach, support, fluid and cave proofs.
"""
from __future__ import annotations

from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from math import ceil, dist, hypot
from threading import Lock
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import Replan
from .base import rec
from .diamond_radar import nearest_layer_ore
from .items import STONE_OR_BETTER_PICKS, bare
from .mine_return import _stair_edge, is_in_known_mine
from .mine_shaft import horizontal_step, saved_shaft_route
from .mining import CARDINALS, SOLID_SUPPORT, MineStepUnsafe, MiningToolUnavailable
from .mining_terrain import mining_blocks
from .ore_ledger import REDSTONE_STOCK_TARGET, mine_reachable_ores_and_record, query_harvestable_memo_ores
from .sightline import block_cell
from .world_memo import memo_for

Cell = tuple[int, int, int]
CAMP_MAX_Y = 0
CAMP_MIN_Y = -62
CAMP_LAYER_DY = 4
CAMP_TUNNEL_DY = 1
CAMP_REDEPTH = 4
CAMP_RADIUS = 8.0
CAMP_TUNNEL_START_Y = -40
CAMP_TUNNEL_STEPS = 8
CAMP_TUNNEL_LIMIT = 48
CAMP_TARGET_RADIUS = 64.0
CAMP_REDSTONE_RADIUS = 4  # One eye-reach face; keep the tunnel cut as the trip's real work.
REDSTONE_ORES = frozenset(("redstone_ore", "deepslate_redstone_ore"))
KIT_FOOD_RESTORE = 24  # Four portions of any edible item (raw meat and bread included).
KIT_FOOD_PORTIONS = 2  # With a near-full bar two bites already buy the walk back.
KIT_FED_FOOD = 17
KIT_COBBLE = 12  # The descent itself keeps cutting cobble on the way down.
KIT_SPARE_STICKS = 2
KIT_SPARE_COBBLE = 3
KIT_SPARE_STONE_PICKS = 2
KIT_SPARE_IRON_USES = 60
KIT_MISS_LIMIT = 2  # Two failed top-ups, then descend with what we carry.
KIT_MISS_WINDOW_S = 90.0  # One counted top-up attempt per window at the surface.
KIT_SURFACE_Y = 50
# C-1533: a recorded trial_chambers anchor is reached by a sealed tunnel from the camp/mine.
TRIAL_TUNNEL_MAX_DIST = 320.0
TRIAL_TUNNEL_MAX_DROP = 64
TRIAL_TUNNEL_BASE_BUDGET_S = 150.0
TRIAL_TUNNEL_BUDGET_PER_BLOCK_S = 1.6
TRIAL_TUNNEL_MAX_BUDGET_S = 600.0
TRIAL_TUNNEL_MIN_CELLS = 32
TRIAL_TUNNEL_MAX_CELLS = 640
_TRIAL_GOALS = frozenset({
    "minecraft_trials_edition", "under_lock_and_key", "who_needs_rockets", "lighten_up",
    "craft_decorated_pot_using_only_sherds",
})
_IRON_OR_BETTER = frozenset({"netherite_pickaxe", "diamond_pickaxe", "iron_pickaxe"})
_STONE_PICK = frozenset({"stone_pickaxe"})
_ROCK = frozenset({
    "stone", "deepslate", "andesite", "diorite", "granite", "tuff", "calcite",
    "dripstone_block", "smooth_basalt", "cobblestone", "cobbled_deepslate",
    "dirt", "coarse_dirt", "clay", "moss_block", "terracotta",
})
_GRAVITY = frozenset({"sand", "red_sand", "gravel", "suspicious_sand", "suspicious_gravel"})
_FLUIDS = frozenset({"water", "lava", "flowing_water", "flowing_lava", "bubble_column"})
_UPPER_CELLS = ("crafting_table", "furnace")


def _name(block: Mapping | None) -> str:
    return bare((block or {}).get("name"))


def _stance(st: Mapping | None) -> Cell | None:
    pos = (st or {}).get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        return None
    try:
        return block_cell(pos)
    except Replan:
        return None


def diamond_camp(state) -> dict | None:
    memo = memo_for(state)
    return memo.get_diamond_camp(dimension="overworld") if memo is not None else None


def camp_cell(camp: Mapping | None) -> Cell | None:
    try:
        return block_cell((camp or {})["pos"])
    except (KeyError, TypeError, ValueError, Replan):
        return None


def camp_route(camp: Mapping | None) -> tuple[Cell, ...]:
    if not camp:
        return ()
    try:
        return tuple(block_cell(cell) for cell in camp.get("route") or ())
    except (TypeError, ValueError, Replan):
        return ()


def route_ready(camp: Mapping | None) -> bool:
    route = camp_route(camp)
    anchor = camp_cell(camp)
    return (len(route) > 1 and anchor is not None and route[-1] == anchor
            and len(set(route)) == len(route)
            and all(_stair_edge(a, b) for a, b in zip(route, route[1:])))


def at_camp(st: Mapping | None, camp: Mapping | None, *, radius: float = CAMP_RADIUS) -> bool:
    here, anchor = _stance(st), camp_cell(camp)
    if here is None or anchor is None:
        return False
    return here == anchor or dist(here, anchor) <= radius


def camp_tunnel_layer(here: Cell, camp: Mapping | None, *, dy: int = CAMP_LAYER_DY) -> bool:
    anchor = camp_cell(camp)
    return (anchor is not None and abs(here[1] - anchor[1]) <= dy
            and here[1] <= CAMP_TUNNEL_START_Y)


def _trial_tunnel_span(here: Cell, target: Cell) -> tuple[float, int]:
    """Horizontal reach and descent of a camp-to-trials tunnel; rise is never cut upwards."""
    return (hypot(target[0] - here[0], target[2] - here[2]), max(0, here[1] - target[1]))


def trial_tunnel_budget_s(here: Cell, target: Cell) -> float:
    """One trip's digging budget for a sealed trial-chambers tunnel, widened with distance (C-1533)."""
    horizontal, drop = _trial_tunnel_span(here, target)
    return round(min(TRIAL_TUNNEL_MAX_BUDGET_S,
                     TRIAL_TUNNEL_BASE_BUDGET_S + TRIAL_TUNNEL_BUDGET_PER_BLOCK_S * (horizontal + drop)), 1)


def trial_tunnel_cells(here: Cell, target: Cell) -> int:
    """Treads one trip may cut before it saves the route; scales with the tunnel length."""
    horizontal, drop = _trial_tunnel_span(here, target)
    return int(min(TRIAL_TUNNEL_MAX_CELLS, max(TRIAL_TUNNEL_MIN_CELLS, ceil(horizontal) + drop + 8)))


def trial_tunnel_evidence(state, here: Cell) -> bool:
    """A verified camp, a sealed mine, or a recorded mine tread may start a sealed tunnel."""
    camp = diamond_camp(state)
    if camp is not None and route_ready(camp):
        return True
    if state.is_in_sealed_shelter():
        return True
    return is_in_known_mine(state, (here[0] + 0.5, float(here[1]), here[2] + 0.5), require_record=True)


def trial_tunnel_ready(state, st: Mapping | None, target: Cell) -> bool:
    """The anchor is at/below a dry mine tread and this account can cut a tunnel to it (C-1533)."""
    if state.world_scope()[0] != "overworld" or state.safety_intent:
        return False
    st = st or {}
    here = _stance(st)
    if here is None or st.get("alive") is False or st.get("on_ground") is not True:
        return False
    try:
        tgt = tuple(int(v) for v in target)
    except (TypeError, ValueError):
        return False
    if len(tgt) != 3 or tgt[1] > here[1] or here[1] - tgt[1] > TRIAL_TUNNEL_MAX_DROP:
        return False
    horizontal, _ = _trial_tunnel_span(here, tgt)
    if not 1.0 <= horizontal <= TRIAL_TUNNEL_MAX_DIST:
        return False
    if not any(state.count(pick) for pick in STONE_OR_BETTER_PICKS):
        return False
    return trial_tunnel_evidence(state, here)


def trial_tunnel_objective_budget_s(state, memo, goal_id: str) -> float:
    """Widen a trial goal's objective budget for the camp-to-trials tunnel (C-1533)."""
    if goal_id not in _TRIAL_GOALS or memo is None or state.world_scope()[0] != "overworld":
        return 0.0
    st = state.st or {}
    here = _stance(st)
    if here is None or here[1] > 24 or state.safety_intent:
        return 0.0
    dim = "overworld"
    anchors = [tuple(cell) for cell in memo.landmarks("trial_chambers", dimension=dim)
               if not memo.is_blocked(cell, dimension=dim, category="landmark")]
    reachable = [cell for cell in anchors if trial_tunnel_ready(state, st, cell)]
    if not reachable:
        return 0.0
    target = min(reachable, key=lambda cell: (dist(here, cell), cell))
    return trial_tunnel_budget_s(here, target)


def restore_camp_shaft(memo, camp: Mapping | None, *, existing: Mapping | None = None):
    """Rebuild `mine_shaft` from the verified camp route; never overwrite a different/deeper shaft."""
    if memo is None or not route_ready(camp):
        return None
    route = camp_route(camp)
    entry, low = route[0], route[-1]
    heading = camp.get("heading") or [1, 0]
    if existing is not None:
        if block_cell(existing["entry"]) != entry or int(existing["lowest_y"]) <= low[1]:
            return None
        restored = memo.update_mine_shaft(
            dimension="overworld", lowest_y=low[1], lowest_pos=low, heading=heading, route=route,
        )
        return restored or existing
    return memo.set_mine_shaft(
        entry, dimension="overworld", lowest_y=low[1], lowest_pos=low, heading=heading, route=route,
    )


def _pick_entries(inventory: Mapping | None) -> list[dict]:
    inv = inventory or {}
    return [entry for entry in (inv.get("items") or ())
            if isinstance(entry, Mapping) and bare(entry.get("name")) in STONE_OR_BETTER_PICKS]


def _uses_left(entry: Mapping) -> int:
    durability = entry.get("durability")
    if isinstance(durability, (list, tuple)) and len(durability) == 2 and type(durability[0]) is int:
        return durability[0]
    return 250 if bare(entry.get("name")) in _IRON_OR_BETTER else 131


def spare_pick_ready(state) -> bool:
    """A carried spare pick, or the exact stock to cut one at the camp workbench."""
    entries = _pick_entries(state.inventory)
    iron = [e for e in entries if bare(e.get("name")) in _IRON_OR_BETTER and _uses_left(e) > KIT_SPARE_IRON_USES]
    stone = [e for e in entries if bare(e.get("name")) in _STONE_PICK]
    if iron or len(stone) >= KIT_SPARE_STONE_PICKS:
        return True
    return (state.count("stick") >= KIT_SPARE_STICKS
            and state.count("cobblestone") + state.count("cobbled_deepslate") >= KIT_SPARE_COBBLE)


def camp_pick_repair_ready(state, st: Mapping | None = None) -> bool:
    """Iron ingots + a table at the camp can replace a broken pick without a surface trip."""
    camp = diamond_camp(state)
    if camp is None or not route_ready(camp) or not at_camp(st or state.st, camp):
        return False
    if state.count("iron_ingot") < 3 or state.count("stick") < 2:
        return False
    return state.count("crafting_table") >= 1 or "crafting_table" in (camp.get("stations") or {})


def only_stone_picks(state) -> bool:
    """True when the bag can cut rock but nothing that yields diamond drops."""
    entries = _pick_entries(state.inventory)
    return bool(entries) and not any(bare(e.get("name")) in _IRON_OR_BETTER for e in entries)


_KIT_KEYS = ("food", "pick", "cobble")
#: Consecutive failed top-ups per gap, keyed by state; tests reset it explicitly.
_KIT_MISSES: WeakKeyDictionary[object, dict[str, tuple[int, float]]] = WeakKeyDictionary()
_KIT_MISS_LOCK = Lock()


def reset_camp_kit_misses(state=None) -> None:
    """Forget counted top-up attempts (test hook; the counter is otherwise per session)."""
    with _KIT_MISS_LOCK:
        if state is None:
            _KIT_MISSES.clear()
        else:
            _KIT_MISSES.pop(state, None)


def _at_surface(st: Mapping | None) -> bool:
    here = _stance(st)
    return here is not None and here[1] >= KIT_SURFACE_Y


def _note_kit_miss(state, key: str, st: Mapping | None) -> int:
    """Count one failed top-up per window while the bot is at the surface; return the streak."""
    with _KIT_MISS_LOCK:
        record = _KIT_MISSES.get(state) or {}
        count, last = record.get(key, (0, 0.0))
    if not _at_surface(st):
        return count
    now = monotonic()
    if count and now - last < KIT_MISS_WINDOW_S:
        return count
    count += 1
    with _KIT_MISS_LOCK:
        _KIT_MISSES.setdefault(state, {})[key] = (count, now)
    return count


def _clear_kit_miss(state, key: str) -> None:
    with _KIT_MISS_LOCK:
        record = _KIT_MISSES.get(state)
        if record is not None:
            record.pop(key, None)


def _kit_gaps(state) -> dict[str, str]:
    """Currently short kit items, keyed stably so retry counting survives changing counts."""
    from .survival_food import FOOD_RESTORE, inventory_food_restore

    st = state.snapshot()
    restore = inventory_food_restore(state)
    portions = sum(state.count(item) for item in FOOD_RESTORE)
    fed = float(st.get("food", 20) or 0)
    gaps: dict[str, str] = {}
    if not (restore >= KIT_FOOD_RESTORE or (fed >= KIT_FED_FOOD and portions >= KIT_FOOD_PORTIONS)):
        gaps["food"] = f"食物(可回复 {restore}/{KIT_FOOD_RESTORE}，饱食 {fed:g}，{portions} 份)"
    if not spare_pick_ready(state):
        gaps["pick"] = (f"备用镐(石镐>={KIT_SPARE_STONE_PICKS}/铁级耐久>{KIT_SPARE_IRON_USES}"
                        f"/木棍{KIT_SPARE_STICKS}+圆石{KIT_SPARE_COBBLE})")
    cobble = state.count("cobblestone") + state.count("cobbled_deepslate")
    if cobble < KIT_COBBLE:
        gaps["cobble"] = f"圆石 {cobble}/{KIT_COBBLE}"
    return gaps


def camp_kit_missing(state) -> tuple[str, ...]:
    """Surface-resupply gaps still worth another trip, dropping any missed twice."""
    st = state.snapshot()
    gaps = _kit_gaps(state)
    missing: list[str] = []
    for key in _KIT_KEYS:
        if key not in gaps:
            _clear_kit_miss(state, key)
        elif _note_kit_miss(state, key, st) < KIT_MISS_LIMIT:
            missing.append(gaps[key])
    return tuple(missing)


def camp_kit_waived(state) -> tuple[str, ...]:
    """Gaps already missed twice: descend with what we carry instead of looping topside."""
    gaps = _kit_gaps(state)
    with _KIT_MISS_LOCK:
        record = dict(_KIT_MISSES.get(state) or {})
    return tuple(gaps[key] for key in _KIT_KEYS
                 if key in gaps and record.get(key, (0, 0.0))[0] >= KIT_MISS_LIMIT)


def camp_kit_block(state) -> str:
    missing = camp_kit_missing(state)
    if not missing:
        return ""
    return f"钻石层营地补给不足（{'、'.join(missing)}），先回地面补齐再原路下井"


def night_work_ready(state, st: Mapping | None) -> bool:
    """A camp tread on the verified shaft route may keep working through the night."""
    from .night_shelter import is_night_shelter_window, safe_for_night_work

    camp = diamond_camp(state)
    if camp is None or not route_ready(camp):
        return False
    if (st or {}).get("on_ground") is not True or not is_night_shelter_window(st):
        return False
    here, route = _stance(st), camp_route(camp)
    if here is None or (here != camp_cell(camp) and here not in route):
        return False
    return safe_for_night_work(state, st, clear_dist=8.0, verify_isolation=True)


def tunnel_heading(st: Mapping | None, camp: Mapping | None, targets: Iterable[Cell] = ()) -> tuple[int, int]:
    """Bearing toward the nearest same-layer recorded diamond, else the camp's own heading."""
    here = _stance(st)
    if here is not None and camp is not None:
        ore = nearest_layer_ore(here, targets, dy=CAMP_TUNNEL_DY, radius=CAMP_TARGET_RADIUS)
        if ore is not None:
            dx, dz = ore[0] - here[0], ore[2] - here[2]
            if dx or dz:
                if abs(dx) >= abs(dz):
                    return 1 if dx > 0 else -1, 0
                return 0, 1 if dz > 0 else -1
    heading = (camp or {}).get("heading") or ()
    if len(heading) == 2 and (int(heading[0]), int(heading[1])) in CARDINALS:
        return int(heading[0]), int(heading[1])
    return 1, 0


def tunnel_roof_ok(name: str) -> bool:
    """A 1x2 cut may not open a head cell under gravel/sand/lava; it would fall into the lane."""
    return name in SOLID_SUPPORT and name not in _GRAVITY and name not in _FLUIDS


def rock_column_ok(foot: str, head: str, floor: str, roof: str, sides: Iterable[str]) -> bool:
    """Pure 1x2 cut gate: solid rock face, solid footing, non-gravity roof, sealed sides."""
    return (foot in _ROCK and head in _ROCK
            and floor in SOLID_SUPPORT and tunnel_roof_ok(roof)
            and all(name in SOLID_SUPPORT and name not in _FLUIDS for name in sides))


def _column_probes(cell: Cell, origin: Cell) -> tuple[Cell, ...]:
    x, y, z = cell
    column = ((x, y - 1, z), cell, (x, y + 1, z), (x, y + 2, z))
    doorway = {(origin[0], origin[1], origin[2]), (origin[0], origin[1] + 1, origin[2])}
    sides = ((x + dx, y + dy, z + dz) for dx, dz in CARDINALS for dy in (0, 1)
             if (x + dx, y + dy, z + dz) not in doorway)
    return (*column, *sides)


def _turn_heading(heading: tuple[int, int], tried: Iterable[tuple[int, int]]) -> tuple[int, int] | None:
    for turn in ((heading[1], -heading[0]), (-heading[0], -heading[1])):
        if turn not in tried:
            return turn
    return None


def _carve_plan(ex, origin: Cell, *, exclude: Collection[Cell] = ()) -> Cell | None:
    """Pick the first cardinal 1x2 niche whose whole observed column is sealed rock."""
    probes = {cell: _column_probes(cell, origin) for cell in (
        (origin[0] + dx, origin[1], origin[2] + dz) for dx, dz in CARDINALS
        if (origin[0] + dx, origin[1], origin[2] + dz) not in exclude
    )}
    flat = [cell for cells in probes.values() for cell in cells]
    blocks = mining_blocks(ex, flat, force=True)
    for cell, cells in probes.items():
        (floor, foot, head, roof, *side_cells) = cells
        if rock_column_ok(
            _name(blocks.get(foot)), _name(blocks.get(head)), _name(blocks.get(floor)),
            _name(blocks.get(roof)), (_name(blocks.get(side)) for side in side_cells),
        ):
            return cell
    return None


def carve_camp_room(
    ex, state, st: Mapping | None, *, route: Sequence[Cell] = (), picks=frozenset(STONE_OR_BETTER_PICKS),
    tunnel: Sequence[Cell] = (),
) -> Generator[dict, None, Cell | None]:
    """Cut one sealed 1x2 niche beside the shaft tread; keep the shaft tread if no face is safe."""
    here = _stance(st)
    if here is None or (st or {}).get("on_ground") is not True:
        return None
    target = _carve_plan(ex, here, exclude=(*route, *tunnel))
    if target is None:
        return None
    try:
        landing = yield from horizontal_step(
            ex, state, target, allowed_picks=picks, avoid_caves=True, plug_caves=False,
            protected=tuple(route), collect_ores=False,
        )
    except (MineStepUnsafe, MiningToolUnavailable):
        return None
    landed = block_cell(landing) if landing is not None else target
    card_hit("C-1508", f"在 Y={here[1]} 井道旁挖出封闭 1x2 钻石层营地小间")
    return landed


def _route_to(cell: Cell, shaft: Mapping | None, walked: Sequence[Cell]) -> tuple[Cell, ...]:
    if walked:
        if cell in walked:
            walked = walked[:walked.index(cell) + 1]
        elif _stair_edge(walked[-1], cell):
            walked = (*walked, cell)
        if (len(walked) > 1 and walked[-1] == cell and len(set(walked)) == len(walked)
                and all(_stair_edge(a, b) for a, b in zip(walked, walked[1:]))):
            return tuple(walked)
    base = tuple(saved_shaft_route(shaft)) if shaft is not None else ()
    if cell in base:
        return base[:base.index(cell) + 1]
    if base and _stair_edge(base[-1], cell):
        return (*base, cell)
    return ()


def _merged_route(existing: Mapping | None, route: tuple[Cell, ...]) -> tuple[Cell, ...]:
    """Keep the recorded surface entry when a later trip deepens the camp from its own tread."""
    old = camp_route(existing) if existing is not None else ()
    if len(route) < 2 or not old:
        return route
    if route[0] in old:
        merged = old[:old.index(route[0]) + 1] + route[1:]
    elif route[-1] in old:
        merged = old[:old.index(route[-1]) + 1]
    else:
        return route
    if (len(merged) < 2 or merged[-1] != route[-1] or len(set(merged)) != len(merged)
            or not all(_stair_edge(a, b) for a, b in zip(merged, merged[1:]))):
        return route
    return merged


def _camp_stations(memo, cell: Cell) -> dict[str, Cell]:
    stations: dict[str, Cell] = {}
    if memo is None:
        return stations
    for kind in _UPPER_CELLS:
        cells = [tuple(pos) for pos in memo.stations(kind, dimension="overworld")]
        near = [pos for pos in cells if dist(pos, cell) <= 16.0]
        if near:
            stations[kind] = min(near, key=lambda pos: (dist(pos, cell), pos))
    return stations


def ensure_diamond_camp(
    ex, state, st: Mapping | None, *, shaft: Mapping | None = None,
    walked: Sequence[Cell] = (), carve: bool = True,
) -> Generator[dict, None, dict | None]:
    """Register (or deepen) the camp at the first Y<=0 tread; carve a niche once."""
    memo = memo_for(state)
    if memo is None:
        return None
    here = _stance(st)
    if (here is None or here[1] > CAMP_MAX_Y or here[1] < CAMP_MIN_Y
            or (st or {}).get("on_ground") is not True or (st or {}).get("alive") is False):
        return None
    if bare((st or {}).get("dimension")) not in ("", "overworld"):
        return None
    route = _route_to(here, shaft, walked)
    if len(route) < 2:
        return None
    existing = memo.get_diamond_camp(dimension="overworld")
    if existing is not None and here[1] > int(existing["depth"]) - CAMP_REDEPTH:
        return existing
    route = _merged_route(existing, route)
    old_route = camp_route(existing) if existing is not None else ()
    if existing is not None and (not old_route or route[0] != old_route[0]):
        return existing  # A trip that began below the camp cannot re-anchor its surface route.
    if route[0][1] < CAMP_MAX_Y:
        return existing  # A camp needs a dry route from above the diamond layer.
    heading = tuple(shaft["heading"]) if shaft is not None else tuple(
        (existing or {}).get("heading") or (1, 0))
    try:
        record = memo.set_diamond_camp(
            here, dimension="overworld", shaft_entry=route[0], depth=here[1],
            heading=heading, route=route, stations=_camp_stations(memo, here),
        )
    except ValueError:
        return existing
    card_hit("C-1508", f"钻石层营地登记于 Y={here[1]}，共 {len(route)} 级已走来路")
    tunnel = tuple(map(tuple, record.get("tunnel") or ()))
    if carve and existing is None:
        landed = yield from carve_camp_room(
            ex, state, st, route=route, picks=frozenset(STONE_OR_BETTER_PICKS), tunnel=tunnel,
        )
        if landed is not None and landed != here:
            # Stay anchored on the verified shaft tread: a later descent must not cut through the
            # room's own floor, and the camp route has to remain a usable way back up.
            try:
                yield rec("move_to", ex.move_to(pos=[here[0] + 0.5, float(here[1]), here[2] + 0.5], rng=0),
                          pos=list(here))
            except Replan:
                pass
    return record


def _tunnel_targets(memo, cell: Cell, *, radius: float = CAMP_TARGET_RADIUS) -> list[Cell]:
    if memo is None:
        return []
    out: list[Cell] = []
    seen: set[Cell] = set()
    for category in ("diamond_ore_known", "diamond_ore"):
        for entry in memo.query(category, dimension="overworld", origin=cell):
            ore = tuple(entry.pos)
            if ore in seen or dist(cell, ore) > radius or not 0 <= ore[1] - cell[1] <= CAMP_TUNNEL_DY:
                continue
            seen.add(ore)
            out.append(ore)
    out.sort(key=lambda ore: (abs(ore[1] - cell[1]) > CAMP_TUNNEL_DY, dist(cell, ore), ore))
    return out


def camp_redstone_sweep(ex, state, *, protected: Collection[Cell] = ()) -> Generator[dict, None, int]:
    """C-1532: dig a recorded redstone face beside a covered camp tread before cutting on.

    Redstone shares the diamond layer, so every camp trip is also a free Y<=15 supply run.
    Only a memo ore within one eye reach is verified and dug; farther faces wait for a tread
    that brings them into reach, so the trip keeps cutting toward its diamond.
    """
    if state.count("redstone") >= REDSTONE_STOCK_TARGET:
        return 0
    candidates = tuple(query_harvestable_memo_ores(
        state, ("redstone_ore",), dimension="overworld", max_dist=CAMP_REDSTONE_RADIUS, origin=state.st or state.pos,
    ))
    if not candidates:
        return 0
    before = state.count("redstone")
    mined = yield from mine_reachable_ores_and_record(
        ex, state, candidates=candidates, eligible_ores=REDSTONE_ORES, allowed_picks=_IRON_OR_BETTER,
        max_mine=1, excluded=protected, collect_in_place=True,
    )
    if mined and state.count("redstone") > before:
        card_hit("C-1532", f"钻石层营地横巷顺手采红石，库存 {state.count('redstone')}")
    return int(mined or 0)


def camp_tunnel_round(
    ex, state, st: Mapping | None, camp: Mapping | None, *, picks=frozenset(STONE_OR_BETTER_PICKS),
    steps: int = CAMP_TUNNEL_STEPS, deadline: float | None = None, radar=None,
) -> Generator[dict, None, int]:
    """Cut up to `steps` level 1x2 treads toward a recorded diamond, then walk back to camp."""
    memo = memo_for(state)
    anchor, here = camp_cell(camp), _stance(st)
    if anchor is None or here is None or dist(here, anchor) > CAMP_RADIUS:
        return 0
    tunnel = [tuple(cell) for cell in (camp.get("tunnel") or ())] or [anchor]
    route = camp_route(camp)
    targets = _tunnel_targets(memo, here)
    if not targets:
        # C-1529: no recorded diamond here, so spend the camp round on a nearby recorded
        # lava source instead of idling; this never replaces the descent/branch plan.
        from .lava_opportunity import run_opportunistic_lava
        if (yield from run_opportunistic_lava(ex, state)):
            card_hit("C-1529", "营地本轮没有可挖矿目标，顺手完成 24 格内岩浆装桶")
            return 1
        return 0
    heading = tunnel_heading(st, camp, targets)
    night = night_work_ready(state, st)
    travelled: list[Cell] = []
    tried = {heading}
    limit = max(1, int(steps))
    made = 0
    yield from camp_redstone_sweep(ex, state, protected=route)
    here = _stance(state.refresh_status(ex.client, max_age_s=0)) or here
    while made < limit:
        if deadline is not None and monotonic() >= deadline:
            break
        target = (here[0] + heading[0], here[1], here[2] + heading[1])
        try:
            if target in tunnel:
                yield rec("move_to", ex.move_to(pos=[target[0] + 0.5, float(target[1]), target[2] + 0.5], rng=0),
                          pos=list(target))
                landed = target
            else:
                roof_cell = (target[0], target[1] + 2, target[2])
                roof = _name(mining_blocks(ex, [roof_cell], force=True).get(roof_cell))
                if not tunnel_roof_ok(roof):
                    raise MineStepUnsafe("roof", "横巷头顶为沙砾、沙子或岩浆，禁止开凿")
                landing = yield from horizontal_step(
                    ex, state, target, allowed_picks=picks, avoid_caves=True, plug_caves=False,
                    protected=route, collect_ores=False,
                )
                landed = block_cell(landing) if landing is not None else target
        except (MineStepUnsafe, MiningToolUnavailable):
            turn = _turn_heading(heading, tried)
            if turn is None:
                break
            tried.add(turn)
            heading = turn
            continue
        if landed in travelled:
            break
        travelled.append(landed)
        if landed not in tunnel:
            if len(tunnel) < CAMP_TUNNEL_LIMIT:
                tunnel.append(landed)
                if memo is not None:
                    memo.update_diamond_camp(dimension="overworld", tunnel=tunnel)
            made += 1
        here = landed
        if radar is not None:
            radar.scan(ex, state, state.refresh_status(ex.client, max_age_s=0))
        yield from camp_redstone_sweep(ex, state, protected=route)
        here = _stance(state.refresh_status(ex.client, max_age_s=0)) or here
        if any(abs(ore[1] - here[1]) <= CAMP_TUNNEL_DY and dist(ore, here) <= 4.0
               for ore in _tunnel_targets(memo, here, radius=4.5)):
            break
    if travelled:
        card_hit("C-1508", f"钻石层营地沿 {heading} 横挖 {len(travelled)} 格"
                            + ("（夜间继续横挖不返表）" if night else ""))
    for cell in reversed(travelled[:-1]):
        try:
            yield rec("move_to", ex.move_to(pos=[cell[0] + 0.5, float(cell[1]), cell[2] + 0.5], rng=0),
                      pos=list(cell))
        except Replan:
            break
    if travelled:
        try:
            yield rec("move_to", ex.move_to(pos=[anchor[0] + 0.5, float(anchor[1]), anchor[2] + 0.5], rng=0),
                      pos=list(anchor))
        except Replan:
            pass
    return len(travelled)


__all__ = [
    "CAMP_LAYER_DY", "CAMP_MAX_Y", "CAMP_MIN_Y", "CAMP_RADIUS", "CAMP_TUNNEL_START_Y",
    "at_camp", "camp_cell", "camp_kit_block", "camp_kit_missing", "camp_kit_waived",
    "reset_camp_kit_misses",
    "camp_route", "camp_tunnel_round", "camp_tunnel_layer", "carve_camp_room",
    "diamond_camp", "ensure_diamond_camp", "night_work_ready",
    "camp_pick_repair_ready", "only_stone_picks", "restore_camp_shaft", "rock_column_ok", "route_ready",
    "spare_pick_ready", "tunnel_heading", "tunnel_roof_ok",
    "TRIAL_TUNNEL_MAX_DIST", "trial_tunnel_budget_s", "trial_tunnel_cells",
    "trial_tunnel_evidence", "trial_tunnel_objective_budget_s", "trial_tunnel_ready",
]
