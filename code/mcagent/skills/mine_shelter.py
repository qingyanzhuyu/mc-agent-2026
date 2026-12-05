"""Seal a recorded mine tread and keep excavation on the enclosed side of its plugs."""
from collections.abc import Mapping
from contextlib import closing, contextmanager
from itertools import chain
from time import monotonic, sleep

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan, is_mine_night_window
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .camp_plan import full_without_pickup_stack, is_protected_cell
from .diamond_branch import (
    DEEP_DIAMOND_MIN_CUTS, DEEP_DIAMOND_RIB_LENGTH, DEEP_DIAMOND_RIB_SPACING, DEEP_DIAMOND_Y,
    mark_deep_diamond_rib,
)
from .diamond_site import DIAMOND_ORES
from .items import (
    NAV_FAIL_CODES, OPEN_AIR, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, bare, is_open_air_block, stack_remaining_durability,
)
from .mine_return import _stair_edge, is_in_known_mine, record_mine_trail, recorded_mine_waypoints
from .mine_shaft import IRON_LAYER_Y, BranchProgress, branch_mine_level, saved_shaft_route
from .mining import (
    CARDINALS, CONSERVATION_BLOCKS, SOLID_SUPPORT, STAIR_GRAVITY_BLOCKS, MineStepUnsafe, dry_footing,
    matches_fluid, mine_step,
)
from .mining_terrain import mining_blocks
from .nav import overlaps_player_aabb
from .night_shelter import (
    DEEP_MINE_NO_FOOD_MINE_FLOOR, DEEP_MINE_WORK_MAX_Y, DEEP_MINE_WORK_MIN_FOOD,
    _box_solid, _is_finite_num, _is_solid_stable, _night_mine_hostile_blocker, _pick_edible_food,
    _SOFT_DIG_BLOCKS, deep_sealed_mine, hostile_clear, is_night_shelter_window,
    safe_for_night_work, shelter_at_stance, shelter_hazard,
)
from .ore_ledger import (
    IRON_OR_BETTER_PICK_ORDER, REDSTONE_STOCK_TARGET, mine_reachable_ores_and_record, query_harvestable_memo_ores,
    required_picks_for_ore,
)
from .shelter_terrain import needs_dry_state, shelter_blocks
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist, foot_center
from .surface_return import confirmed_surface, has_surface_exemption
from .voxel_cache import track_local_mutation
from .world_memo import is_water_bucket_source, memo_for

KIND = 'mine'
MINE_WORK_MIN_FOOD = 18
_BUILDING_BLOCK = 'cobblestone'
BRANCH_PLUG_RESERVE = 2
SHELTER_DESCENT_Y = 16
_STONE_PICK = frozenset({'stone_pickaxe'})
_REFUGE_PICKS = frozenset(PICKAXE_ORDER)
_IRON_DESCENT_START_Y = 24
_DIAMOND_DESCENT_START_Y = -16
_SEALED_DIAMOND_Y = DEEP_DIAMOND_Y
_DIAMOND_DESCENT_BATCH_STEPS = 8
_RETREAT_BRANCH_TREADS = 3
_SIDE_WALL_UNSAFE = '矿道横向存在未确认实体的侧壁或液体'
# C-1554: a lenient descent column is three cuts; unconfirmed reads are admitted, real dangers are not.
_LENIENT_CUTS = 3
_LENIENT_ROCK = frozenset({'stone', 'deepslate', 'dirt'})
_LENIENT_FIRE = frozenset({'fire', 'soul_fire', 'campfire', 'soul_campfire', 'magma_block'})
_LENIENT_FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_LENIENT_STOP = object()  # A just-sealed breach stops the batch like mine_step's (None, True).
# A plugged tread cannot change without an attack or our own edit; one read per tread is enough.
_SEAL_RECHECK_S = 6.0
_SEAL_HURT_S = 8.0
# Section-masked cells fall back to /get_block; a sub-second batch reuse keeps that fallback from
# repeating the same cells twice in one step (C-1525).
_SEAL_FALLBACK_AGE_S = 0.35
_SEAL_READ: 'tuple[tuple, float, bool] | None' = None  # (key, checked_at, intact) for the last intact seal


class MineSealUnavailable(Replan):
    """The full seal was rejected before placing any blocks."""


class _UnsafeSideWall(MineSealUnavailable):
    pass


class _GravitySealWall(_UnsafeSideWall):
    """Known sand or gravel can be bypassed, but cannot serve as a seal wall."""


class _WideSideOpening(MineSealUnavailable):
    pass


class _MineBoundaryBlocked(MineStepUnsafe):
    """The sealed segment does not authorize the requested step."""


def _up(cell, n=1):
    x, y, z = cell
    return x, y + n, z


def _faces(cell):
    x, y, z = cell
    return (*((x + dx, y, z + dz) for dx, dz in CARDINALS), _up(cell, -1), _up(cell))


def _read(ex, cells, *, masked=()):
    return shelter_blocks(ex.client, cells, dimension='overworld', force=True, needs_state=needs_dry_state,
                          solid_only=masked, reason='矿道封口复核',
                          point_max_age_s=_SEAL_FALLBACK_AGE_S)


def _seal_key(state, info, plugs):
    """Identify one seal reading: same seal, same tread, same plugs, same world."""
    pos = state.st.get('pos')
    here = block_cell(pos) if isinstance(pos, (list, tuple)) and len(pos) >= 3 else None
    return (info.get('scope'), tuple(info.get('pos') or ()), info.get('entered_at'), here, plugs)


def _seal_recent(state):
    return state.get_recent_hurt(max_age_s=_SEAL_HURT_S) is not None


def mine_night_site(state, st, *, shaft_only=False):
    """Return the uphill neighbor on an actual recorded route, not a depth-only hint."""
    match = _mine_night_route(state, st, shaft_only=shaft_only)
    if match is not None:
        route, i = match
        return block_cell(route[i - 1])
    return None


def _surface_blocks_seal(state, cell):
    if confirmed_surface(state) == cell or has_surface_exemption(state, cell):
        card_hit("C-1031", "已确认返表落点或其露天邻域，跳过矿道封口")
        return True
    return False


def _mine_night_route(state, st, *, shaft_only=False):
    if (not isinstance(st, Mapping) or not is_mine_night_window(st) or st.get('on_ground') is not True
            or not st.get('pos') or state.world_scope()[0] != 'overworld'):
        return None
    here = block_cell(st['pos'])
    if _surface_blocks_seal(state, here):
        return None
    if not is_in_known_mine(state, st['pos'], recorded_only=True):
        return None
    routes = () if shaft_only else recorded_mine_waypoints(state)
    if shaft := saved_shaft_route(memo_for(state).get_mine_shaft()):
        routes = chain((shaft,), routes)
    for route in routes:
        prev = None
        for i, wp in enumerate(route):
            cell = block_cell(wp)
            if cell == here and prev is not None and _stair_edge(prev, here):
                return route, i
            prev = cell
    return None


def _picks(state, uses, allowed=STONE_OR_BETTER_PICKS):
    inv = state.inventory
    held, offhand = inv.get('held') or {}, inv.get('offhand') or {}
    held_name, offhand_slot = bare(held.get('name')), offhand.get('slot')
    return frozenset(name for row in inv.get('items') or ()
                     if isinstance(row, Mapping) and (name := bare(row.get('name'))) in allowed
                     and (offhand_slot is None or row.get('slot') != offhand_slot)
                     and (stack_remaining_durability(held if name == held_name else row) or 0) >= uses)


def mine_plug_pick(state, uses=1):
    # Cobblestone plugs don't require the tier used to harvest the surrounding ores.
    available = _picks(state, uses, PICKAXE_ORDER)
    return next((pick for pick in PICKAXE_ORDER if pick in available), None)


def mine_needs_dusk_resupply(state, st):
    """Avoid closing a mine before dark if hunger would prevent all sealed work."""
    if not is_mine_night_window(st) or is_night_shelter_window(st) or not (pos := st.get('pos')):
        return False
    floor = DEEP_MINE_WORK_MIN_FOOD if pos[1] < DEEP_MINE_WORK_MAX_Y else MINE_WORK_MIN_FOOD
    if st.get('food', 0) >= floor:
        return False
    from ..loop.starter_skills import best_food

    return best_food(state) is None


def can_seal_mine(state, st):
    return (isinstance(st, Mapping) and is_mine_night_window(st) and st.get('on_ground') is True
            and not mine_needs_dusk_resupply(state, st)
            and not mine_shelter_retreat(state, st)
            and state.count(_BUILDING_BLOCK) > 0 and bool(_picks(state, 1))
            and safe_for_night_work(state, st, clear_dist=12.0, min_hp=0)
            and mine_night_site(state, st) is not None)


def mine_shelter_hazard(state, st, info):
    if state.get_recent_hurt(max_age_s=4.0):
        return True
    hostile = st.get('nearest_hostile') or {}
    pos = hostile.get('pos') if isinstance(hostile, Mapping) else None
    # A mob outside a solid plug pauses mining, but does not warrant opening it.
    return bool(pos and block_cell(pos) in info['mine_cells'])


def mine_shelter_at_stance(state, st=None):
    info = shelter_at_stance(state, state.st if st is None else st)
    return info if info is not None and info.get('kind') == KIND else None


def mine_work_scope(goal, info):
    return f'{goal}:mine_shelter:{info["scope"]}:{info["pos"]}'


def mine_transition_relog_protected(state, st):
    info = mine_shelter_at_stance(state, st)
    return (info is not None and not any(info.get(k) for k in ('retreat', 'building', 'refuge_only'))
            and (info.get('opening') or (info.get('pending_cut') and hostile_clear(st, 12.0)))
            and not mine_shelter_hazard(state, st, info) and not shelter_hazard(state, st))


def on_reopened_mine_tread(state, st):
    return (bool(st.get('pos')) and st.get('on_ground') is True and not shelter_hazard(state, st)
            and not state.get_recent_hurt(max_age_s=4.0)
            and memo_for(state).mine_shelter_reopened(state.world_scope(), block_cell(st['pos'])))


def mine_seals_intact(ex, info, *, state=None, force=False):
    """Recheck the plugs at most once per tread; a broken seal always re-reads."""
    global _SEAL_READ
    plugs = tuple(info['exit_plan']['seal_cells']) + tuple(info['breach_plugs'])
    key = _seal_key(state, info, plugs) if state is not None else None
    now = monotonic()
    if key is not None and not force:
        cached = _SEAL_READ
        if (cached is not None and cached[0] == key and cached[2]
                and now - cached[1] <= _SEAL_RECHECK_S and not _seal_recent(state)):
            card_hit('C-1525', '封口格未变且无受伤，复用本踩踏点最近一次封口复核')
            return True
    intact = all(_box_solid(b) for b in _read(ex, plugs, masked=plugs).values())
    _SEAL_READ = (key, now, intact) if key is not None and intact else None
    return intact


def check_mine_seals(ex, state, info):
    if not mine_seals_intact(ex, info, state=state):
        _mark_retreat(state, info)
        card_hit('C-646', '复核发现原封口失效，改走记录出口撤离')
        return False
    return True


def _sealed_mine_stance(state, st, info):
    """The stance is a verified tread of this very sealed mine, not merely 'sealed'."""
    if info.get('kind') != KIND or not info.get('cap'):
        return False
    stance = shelter_at_stance(state, st)
    return stance is not None and stance.get('pos') == info.get('pos')


def _sealed_mine_low_food_ok(state, st):
    """Low food is survivable inside a closed mine; only real emergency rations matter."""
    food = st.get('food')
    if not _is_finite_num(food) or food < DEEP_MINE_NO_FOOD_MINE_FLOOR:
        return False
    return food >= 10 or _pick_edible_food(state, emergency=True) is None


def mine_work_safe(state, st, info, *, in_place=False, descent=False, client=None):
    if (any(info.get(k) for k in ('opening', 'building', 'pending_cut', 'retreat', 'hunt_window'))
            or (state.safety_intent or {}).get('severity') == 'urgent'
            or not state.is_in_sealed_shelter() or not is_mine_night_window(st)
            or st.get('on_ground') is not True):
        return False
    relaxed_food = _sealed_mine_stance(state, st, info) and _sealed_mine_low_food_ok(state, st)
    if not (in_place or descent):
        food = st.get('food', 0)
        food_ok = food >= MINE_WORK_MIN_FOOD or deep_sealed_mine(state, st)
        if not food_ok:
            if not relaxed_food:
                return False
            card_hit('C-1510', f'封口矿道饱食 {food} 且无可食口粮，仍允许就地作业')
        return safe_for_night_work(state, st, clear_dist=12.0, min_hp=14.0 if food_ok else 10.0,
                                   client=client, verify_isolation=True)

    if not info.get('cap'):
        return False
    food = st.get('food')
    if descent and (not _is_finite_num(food) or food < DEEP_MINE_NO_FOOD_MINE_FLOOR
                    or (food < 10 and _pick_edible_food(state, emergency=True) is not None)):
        return False
    if not safe_for_night_work(state, st, clear_dist=12.0, min_hp=4.0 if in_place else 8.0,
                               client=client, verify_isolation=True, sealed_work=True):
        return False
    deep = info.get('kind') == KIND and st['pos'][1] < DEEP_MINE_WORK_MAX_Y
    if not deep and relaxed_food and _is_finite_num(food) and food < MINE_WORK_MIN_FOOD:
        # Only the food floor moves; health still had to pass safe_for_night_work above.
        card_hit('C-1510', f'封口矿道饱食 {food} 且无可食口粮，放宽非深层作业门槛')
        return True
    if not deep and (st['health'] < 14.0 or not _is_finite_num(food) or food < MINE_WORK_MIN_FOOD):
        card_hit('C-1348', '保留原封口继续下探' if descent else '浅层封口矿道放行低血食原地作业')
    elif deep and in_place and (st['health'] < 8.0 or (_is_finite_num(food) and food < 6)):
        card_hit('C-1348', '深层封口矿道放行低血食原地作业')
    elif deep and descent and food < DEEP_MINE_WORK_MIN_FOOD and st['health'] < 10.0:
        card_hit('C-1348', '深层封口矿道中血量继续下探')
    return True


def mine_work_ready(
    state, st, info, picks=STONE_OR_BETTER_PICKS, *, client=None, branch=False, table_recess=False, descent=False,
):
    return ((table_recess or not (info.get('mining_exhausted') or info.get('shallow_descent_blocked')))
            and mine_work_safe(state, st, info, client=client, descent=descent)
            and state.count(_BUILDING_BLOCK) >= (BRANCH_PLUG_RESERVE if branch else 1)
            and bool(_picks(state, info['exit_pick_uses'] + 1, picks)))


def shallow_mine_exit_ready(state, st, info):
    # Opening exposes the uphill route; covered-work threat exemptions do not apply.
    return (info.get('kind') == KIND and not info.get('surface_shelter') and info.get('shallow_descent_blocked')
            and not state.in_safe_mode and state.hp >= 14.0
            and hostile_clear(st, 12.0) and not shelter_hazard(state, st)
            and mine_work_safe(state, st, info)
            and bool(_picks(state, info['exit_pick_uses'] + 1, IRON_OR_BETTER_PICK_ORDER)))


def _descent_target(state, info, y, *, diamond=False):
    # Entry thresholds only start a stair; keep following it across later dispatches.
    committed = info.get('descent_target_y')
    if (y > _SEALED_DIAMOND_Y and (diamond or y > _DIAMOND_DESCENT_START_Y or committed == _SEALED_DIAMOND_Y)
            and _picks(state, info['exit_pick_uses'] + 1, IRON_OR_BETTER_PICK_ORDER)):
        return _SEALED_DIAMOND_Y
    if y > _IRON_DESCENT_START_Y or (y > IRON_LAYER_Y and committed is not None):
        return IRON_LAYER_Y
    return None


def mine_work_candidates(
    state, st, info, *, diamond_count=4, iron_count=8, bucket_prep_only=False, first_iron=False, armor_iron_count=None,
    client=None, armor_item="iron_helmet", lava_bucket_pending=False,
):
    if info.get("hunt_window"):
        return
    stations = info.get('work_stations') or {}
    static_safe = mine_work_safe(state, st, info, in_place=True, client=client)
    bucket = False
    need_lava_bucket = bucket_prep_only and lava_bucket_pending and not state.count('bucket')
    if static_safe:
        from .iron_gear import (
            FIRST_IRON_BOOTS_INGOTS, FIRST_IRON_HELMET_INGOTS, _can_craft,
            first_pick_and_armor_funded, iron_gear_protection_allowed,
        )
        from .pick_budget import bucket_kit_priority
        from .shelter_work import (
            SmeltShelterIron, _could_craft_furnace, _gear_candidates, _mine_station_slots,
            _shelter_iron_load_deferred, _smelt_inputs, shelter_food_ready,
        )

        table = stations.get('crafting_table')
        table_ready = table is not None and eye_to_block_dist(st, table) <= STATION_EYE_REACH
        armor_ready = (not bucket_prep_only and armor_iron_count == 0
                       and not info.get('craft_worksite_blocked')
                       and _can_craft(armor_item, state, info) and iron_gear_protection_allowed(state, armor_item))
        armor_first = armor_ready and not first_pick_and_armor_funded(
            state, FIRST_IRON_BOOTS_INGOTS if armor_item == "iron_boots" else FIRST_IRON_HELMET_INGOTS,
        )
        if (first_iron and not armor_first and not info.get('craft_worksite_blocked')
                and _can_craft('iron_pickaxe', state, info)):
            if table_ready:
                yield 'craft_iron_gear', {'item': 'iron_pickaxe'}
            elif st['food'] >= DEEP_MINE_NO_FOOD_MINE_FLOOR:
                if _mine_station_slots(state, st, info):
                    yield 'craft_iron_gear', {'item': 'iron_pickaxe'}
                elif mine_work_ready(state, st, info, client=client, table_recess=True):
                    card_hit("C-1337", "缺预留台位时允许首镐任务就地开凿台龛")
                    yield 'craft_iron_gear', {'item': 'iron_pickaxe'}
        if armor_ready:
            card_hit("C-1343", f"原 C-1298：封口矿道以当前铁料预算派发首件铁甲 {armor_item}")
            yield "craft_iron_gear", {"item": armor_item}
        need_bucket = need_lava_bucket or bucket_kit_priority(state)
        bucket = (st['food'] >= DEEP_MINE_NO_FOOD_MINE_FLOOR
                  and need_bucket and _can_craft("bucket", state, info))
        if bucket_prep_only and bucket:
            yield "craft_iron_gear", {"item": "bucket"}
        if (((not bucket_prep_only or (need_bucket and state.count('iron_ingot') < 3))
                and (state.count('raw_iron') or stations) and not _shelter_iron_load_deferred(state, info))
                or SmeltShelterIron.ready_to_collect(state, info)):
            yield SmeltShelterIron.name, {}
        if not bucket_prep_only and bucket and armor_iron_count is None:
            yield "craft_iron_gear", {"item": "bucket"}
        if shelter_food_ready(state, st, info):
            yield 'gather_food', {'cook': True, 'hunt': False, 'shelter_only': True}
        if table_ready and not info.get('craft_worksite_blocked') and _could_craft_furnace(
            state, info, *_smelt_inputs(state), has_table=True,
        ):
            yield 'craft_gear', {'item': 'furnace'}
        if (not bucket_prep_only and not info.get('craft_worksite_blocked')
                and (table_ready or (st['food'] >= DEEP_MINE_NO_FOOD_MINE_FLOOR
                                     and _mine_station_slots(state, st, info)))):
            for skill, args in _gear_candidates(state, has_table=table_ready, first_iron=first_iron):
                if not bucket or args['item'] != 'bucket':
                    yield skill, args
        if (not bucket_prep_only and stations.get('furnace') is not None
                and state.count('raw_copper') >= 2):
            from .copper_smelt import SmeltCopper

            if SmeltCopper().can_start(state):
                card_hit('C-1510', '封口矿道已有炉且粗铜富余，就地炼铜清包')
                yield SmeltCopper.name, {}
    if info.get('surface_shelter'):
        yield 'night_shelter_descent', {}
    if static_safe and mine_work_ready(state, st, info, client=client):
        if need_lava_bucket and (shortfall := 3 - state.count('iron_ingot')) > 0:
            from .iron import carried_iron_input_count

            # The enclosing readiness check already reserves a usable stone-tier or better pick.
            if carried_iron_input_count(state) < shortfall:
                yield 'smelt_iron', {'count': shortfall}
        if not bucket_prep_only and armor_iron_count is not None:
            from .iron import carried_iron_input_count
            from .pick_budget import iron_pick_count

            if iron_pick_count(state) and armor_iron_count > carried_iron_input_count(state):
                yield "smelt_iron", {"count": armor_iron_count}
        y = block_cell(st['pos'])[1]
        if state.count('diamond') < diamond_count and (
                y <= _DIAMOND_DESCENT_START_Y or _descent_target(state, info, y) == _SEALED_DIAMOND_Y):
            yield 'mine_diamond', {'count': diamond_count}
        if not bucket_prep_only and armor_iron_count is None and state.count('raw_iron') < iron_count:
            yield 'smelt_iron', {} if iron_count == 8 else {'count': iron_count}


def _can_place_from(ex, st, cell, *, cache=None):
    return not overlaps_player_aabb(st['pos'], cell) and can_reach_block(ex, st, cell, cache=cache)


def _place(ex, state, st, cell, item=_BUILDING_BLOCK):
    if is_protected_cell(cell) or not _can_place_from(ex, st, cell):
        raise Replan('矿道封口格不可原地安全触达')
    with track_local_mutation(ex, state, cell, kind='place', dimension='overworld'):
        result = ex.place(item, pos=list(cell), stop_on=('hurt', 'death'), retries=0)
    yield rec('place', result, pos=list(cell), item=item)
    if result.get('interrupted_by') or result.get('dimension_changed'):
        raise Replan('矿道封口受到安全中断')
    if bare(_read(ex, (cell,))[cell].get('name')) != item:
        raise Replan('未确认矿道封口落位')


def _mark_retreat(state, info):
    state.set_sealed_shelter({**info, 'opening': True, 'retreat': True})


def _avoid_reseal(state, root):
    memo_for(state).mark_unreachable(root, category='mine_shelter', error_code='unsafe_enclosure')


@contextmanager
def _building_seal(state, info, rear_plugs):
    scope, root = info['scope'], info['pos']
    memo_for(state).record_mine_shelter_exit(scope, root, rear_plugs)
    state.set_sealed_shelter({**info, 'building': True})
    built = False
    try:
        yield
        built = True
    finally:
        if state.world_scope() == scope:
            if built:
                state.set_sealed_shelter(info)
            else:
                _mark_retreat(state, info)


def _solid_side(block):
    info = BLOCK_TABLE.get(bare(block.get('name')))
    return info is not None and info.collision == 'block' and not info.transparent and _is_solid_stable(block)


def _tread_center(cell):
    return [cell[0] + 0.5, float(cell[1]), cell[2] + 0.5]


def _seal_plan(ex, state, root, rear):
    """Validate the enclosure independently of the player's sub-block position."""
    x, y, z = root
    dx, dz = rear[0] - x, rear[2] - z
    levels = (y, y + 1, y + 2)
    sides = tuple((x + a, h, z + b) for a, b in CARDINALS for h in levels)
    column = tuple(_up(root, k) for k in (-1, 0, 1, 2, 3))
    exit_col = tuple(_up(rear, k) for k in (-1, 0, 1))
    lateral = ((-dz, dx), (dz, -dx))
    side_floors = tuple((x + a, y - 1, z + b) for a, b in lateral)
    snap = _read(ex, (*column, *sides, *exit_col, *side_floors))
    height = 3 if is_open_air_block(snap[column[3]]) else 2
    air = column[1:1 + height]
    if (not all(is_open_air_block(snap[p]) for p in air) or not _is_solid_stable(snap[column[0]])
            or not _is_solid_stable(snap[column[1 + height]]) or not _is_solid_stable(snap[exit_col[0]])
            or not all(is_open_air_block(snap[p]) for p in exit_col[1:])):
        raise MineSealUnavailable('矿道封口前未确认干燥地板、顶板及原路出口')
    walls = []
    gravity_wall = False
    for a, b in ((dx, dz), (-dx, -dz), *lateral):
        is_side = (a, b) in lateral
        holes = []
        for h in levels[:height]:
            cell = x + a, h, z + b
            block = snap[cell]
            if (_solid_side if is_side else _is_solid_stable)(block):
                continue
            if bare(block.get('name')) in STAIR_GRAVITY_BLOCKS:
                gravity_wall = True
                continue
            if not is_open_air_block(block):
                raise _UnsafeSideWall(_SIDE_WALL_UNSAFE)
            holes.append(cell)
        walls.append(tuple(holes))
    rear_plugs, front_plugs = walls[:2]
    side_plugs = walls[2] + walls[3]
    if len(side_plugs) > 2:
        raise _WideSideOpening(_SIDE_WALL_UNSAFE)
    if len(rear_plugs) > 2 or len(front_plugs) > 2:
        raise MineSealUnavailable('矿道开口高于两格，不能安全封堵')
    for cell in side_plugs:  # From bottom to top; a lower plug can support the next one.
        below = _up(cell, -1)
        if below not in side_plugs and not _solid_side(snap[below]):
            if not is_open_air_block(snap[below]):
                raise _UnsafeSideWall(_SIDE_WALL_UNSAFE)
            raise MineSealUnavailable(_SIDE_WALL_UNSAFE)
    if gravity_wall:
        raise _GravitySealWall(_SIDE_WALL_UNSAFE)
    plugs = front_plugs + side_plugs + rear_plugs
    reserve = 4 if side_plugs else 0
    if (not rear_plugs or state.count(_BUILDING_BLOCK) < len(plugs) + reserve or not _picks(state, len(plugs))
            or any(is_protected_cell(p) for p in plugs)):
        raise MineSealUnavailable('圆石、可拆出口耐久或可放置开口不足，保留原矿道')
    return air, rear_plugs, front_plugs, side_plugs, lateral[0], snap


def _dry_retreat_step(ex, origin, dest):
    floor = _up(dest, -1)
    clearance = (dest, _up(dest))
    if dest[1] > origin[1]:
        clearance += (_up(origin, 2),)
    snap = _read(ex, (floor, *clearance))
    return _solid_side(snap[floor]) and all(is_open_air_block(snap[p]) for p in clearance)


def _seal_retreat(ex, state, st, route, index):
    """Probe at most six treads uphill on the same route before taking a step."""
    path = []
    origin = block_cell(route[index])
    for i in range(index - 1, max(0, index - 7), -1):
        dest, rear = block_cell(route[i]), block_cell(route[i - 1])
        if _surface_blocks_seal(state, dest):
            break
        if not _stair_edge(dest, origin) or not _dry_retreat_step(ex, origin, dest):
            break
        if i == index - 3:
            card_hit('C-1274', '矿道封口上探超过原先两步')
        path.append(dest)
        origin = dest
        if not _stair_edge(rear, dest):
            break
        try:
            _, rear_plugs, front_plugs, side_plugs, _, snap = _seal_plan(ex, state, dest, rear)
        except _UnsafeSideWall:
            card_hit('C-1274', '退路踏格干燥可站，跳过不宜封口的侧壁')
            continue
        except MineSealUnavailable:
            continue
        centered = {**st, 'pos': _tread_center(dest)}
        if all(_can_place_from(ex, centered, p, cache=snap) for p in (*front_plugs, *side_plugs, *rear_plugs)):
            return path, rear
    return (), None


def seal_mine(ex, state, st, *, diamond_shaft=None):
    """Close a recorded mine tread while preserving a verified uphill exit."""
    state.refresh_inventory(ex.client)
    if not can_seal_mine(state, st) or (match := _mine_night_route(state, st)) is None:
        raise Replan('当前不满足就地封矿道条件')
    route, index = match
    rear = block_cell(route[index - 1])
    root = start = block_cell(st['pos'])
    scope, epoch = state.world_scope(), ex._preempt_epoch

    def live_stance():
        live = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or (state.safety_intent or {}).get('severity') == 'urgent'
                or not live.get('pos') or block_cell(live['pos']) != root
                or not is_mine_night_window(live) or live.get('on_ground') is not True
                or not safe_for_night_work(state, live, clear_dist=12.0, min_hp=0)):
            raise Replan('封矿道期间站位、时段或敌情变化')
        return live

    def reject_plan():
        _avoid_reseal(state, root)
        card_hit('C-646', '未证实矿道可封且可拆，保留原路撤离')

    center = _tread_center(root)
    recentered = False
    while True:
        try:
            air, rear_plugs, front_plugs, side_plugs, heading, snap = _seal_plan(ex, state, root, rear)
        except (_WideSideOpening, _GravitySealWall) as err:
            if diamond_shaft is not None:
                raise
            if isinstance(err, _GravitySealWall):
                card_hit('C-1274', '起点砂砾墙不可封，沿已记录矿道寻找上方封口')
            path, new_rear = _seal_retreat(ex, state, st, route, index) if root == start else ((), None)
            if not path:
                reject_plan()
                raise
            for dest in path:
                live_stance()
                if not _dry_retreat_step(ex, root, dest):
                    raise Replan('回退落脚不再干燥可站')
                center = _tread_center(dest)
                result = ex.move_to(pos=center, rng=0, timeout=4.0, retries=0, stop_on=('hurt', 'death'))
                yield rec('move_to', result, pos=center, reason='mine_seal_backtrack')
                if result.get('interrupted_by') or result.get('dimension_changed'):
                    raise Replan('矿道封口回退受到安全中断')
                root = dest
                st = live_stance()
            rear = new_rear
            recentered = False
            if isinstance(err, _WideSideOpening):
                card_hit('C-976', '侧口超过两格，沿记录矿道回退到可封断面')
            continue
        except MineSealUnavailable:
            reject_plan()
            raise
        if diamond_shaft is not None:
            count, interior, observe_interior = diamond_shaft
            verified_air = observe_interior(root, air, rear_plugs, front_plugs, side_plugs)
            if not verified_air:
                reject_plan()
                card_hit("C-1389", "旧钻井下阶封闭校验失败，记录当前矿阶封口退避")
                raise MineSealUnavailable('旧井下阶不再完整封闭，保留原矿道')
            air, front_plugs = verified_air, ()
        plugs = front_plugs + side_plugs + rear_plugs
        if all(_can_place_from(ex, st, p, cache=snap) for p in plugs):
            break
        if recentered or max(abs(st['pos'][i] - center[i]) for i in (0, 2)) <= 0.12:
            reject_plan()
            raise MineSealUnavailable('站位无法安全触达封口，保留原矿道')
        live_stance()
        try:
            result = ex.move_to(pos=center, rng=0, timeout=4.0, retries=0, stop_on=('hurt', 'death'))
        except Replan as err:
            if str(err).partition(':')[0] in (*NAV_FAIL_CODES, 'timeout'):
                live_stance()
                reject_plan()
            raise
        card_hit('C-646', '封口站位偏离矿阶格心，先微步回中再复核')
        yield rec('move_to', result, pos=center, reason='mine_seal_recenter')
        st = live_stance()
        if result.get('interrupted_by') or result.get('dimension_changed'):
            raise Replan('矿道封口回中受到安全中断')
        recentered = True

    # Keep the ascent free until the far wall is closed. Record partial construction before the first action.
    info = {'kind': KIND, 'scope': scope, 'dim': 'overworld', 'pos': root, 'cap': rear_plugs[-1],
            'mine_cells': {root: None}, 'work_air': air, 'exit_cells': (rear,),
            'exit_pick_uses': len(plugs), 'exit_plan': {'seal_cells': rear_plugs + front_plugs + side_plugs},
            'breach_plugs': (),
            'heading': heading, 'entered_at': monotonic()}
    if diamond_shaft is not None:
        info['mine_cells'].update((lower, upper) for upper, lower in zip(interior, interior[1:]))
        info['remembered_diamond_count'] = count
        info['remembered_diamond_route'] = interior
    with _building_seal(state, info, rear_plugs):
        for cell in plugs:
            live = live_stance()
            is_side = cell in side_plugs
            below = _up(cell, -1)
            blocks = _read(ex, (cell, below) if is_side else (cell,))
            if not is_open_air_block(blocks[cell]):
                raise Replan('计划封堵的开口已变化')
            if is_side and not _solid_side(blocks[below]):
                raise Replan('侧向封口失去实心支撑')
            yield from _place(ex, state, live, cell)
            if side_plugs and cell == side_plugs[-1]:
                card_hit('C-976', '圆石补齐有支撑的一至两格纯空气侧口')
    state.refresh_inventory(ex.client)
    card_hit('C-646', '确认自家矿道封口，留在地下过夜')


def _closed_mine_face(block):
    return _box_solid(block) or (bare(block.get('name')) in SOLID_SUPPORT and _is_solid_stable(block))


def _boundary_open(ex, cell, air, *, allow_unconfirmed=False):
    faces = _faces(cell)
    snap = _read(ex, (cell, *faces), masked=tuple(p for p in faces if p not in air))
    foreign = any(
        not (allow_unconfirmed and _lenient_unconfirmed(snap[p]))
        and not _closed_mine_face(snap[p])
        and not (p in air and is_open_air_block(snap[p])) for p in faces
    )
    return snap[cell], foreign


def repair_mine_cut(ex, state, info, *, allow_unconfirmed_boundary=False):
    """Recheck the last cut before any further dig, movement or sheltered wait."""
    cell = info.get('pending_cut')
    if cell is None:
        return False
    st = state.refresh_status(ex.client, max_age_s=0)
    try:
        if (state.world_scope() != info['scope'] or not st.get('pos')
                or block_cell(st['pos']) not in info['mine_cells']):
            raise Replan('开凿后未确认仍在封口矿段内')
        block, foreign = _boundary_open(
            ex, cell, info['work_air'], allow_unconfirmed=allow_unconfirmed_boundary,
        )
        if is_open_air_block(block) or matches_fluid(block):
            if foreign or matches_fluid(block):
                yield from _place(ex, state, st, cell)
                info['breach_plugs'] += (cell,)
                card_hit('C-646', '支线新通洞穴或流体，下一动作立即补封')
            else:
                info['work_air'] += (cell,)
        elif not _is_solid_stable(block):
            raise Replan('未能确认矿道开凿格仍封闭')
        elif foreign and bare(block.get('name')) == _BUILDING_BLOCK:
            # A prior place may have completed before the generator was aborted.
            info['breach_plugs'] += (cell,)
    except (Replan, ApiError):
        if state.world_scope() == info['scope']:
            _mark_retreat(state, info)
            card_hit('C-646', '支线破口无法补封，改走记录出口撤离')
        raise
    del info['pending_cut']
    state.set_sealed_shelter(info)
    return cell in info['breach_plugs']


def _water_source(block):
    return is_water_bucket_source(bare((block or {}).get('name')), (block or {}).get('properties'))


def _clear_wet_retreat(ex, state, dest):
    """C-1574: clear water that blocks a recorded retreat tread instead of refusing the only way out."""
    probes = tuple(dict.fromkeys((dest, *_faces(dest))))
    blocks = _read(ex, probes)
    wet = [p for p in (dest, _up(dest)) if bare(blocks.get(p, {}).get('name')) == 'water']
    if not wet:
        return False
    st = state.refresh_status(ex.client, max_age_s=0)
    if not st.get('pos'):
        return False
    sources = [p for p in probes
               if p != _up(dest, -1) and _water_source(blocks.get(p))
               and not overlaps_player_aabb(st['pos'], p) and can_reach_block(ex, st, p)]
    sources.sort(key=lambda p: (p != dest, eye_to_block_dist(st, p)))
    for cell in sources:
        state.refresh_inventory(ex.client)
        if state.count('bucket') < 1:
            break
        try:
            with track_local_mutation(ex, state, cell, kind='fluid', dimension='overworld'):
                receipt = ex.interact(pos=list(cell), item='bucket', stop_on=('hurt', 'death'), retries=0)
        except Replan as err:
            if failure(err)[0] == 'interrupted' or '抢占' in str(err):
                raise
            yield rec('interact', {'error_code': failure(err)[0]}, pos=list(cell), item='bucket',
                      reason='mine_shelter_dry_retreat')
            continue
        yield rec('interact', receipt, pos=list(cell), item='bucket', reason='mine_shelter_dry_retreat')
        if receipt.get('interrupted_by') or receipt.get('dimension_changed'):
            raise Replan('清理封口矿道退路水源时受到安全中断')
        state.refresh_inventory(ex.client)
        card_hit('C-1574', '舀走堵在封口矿道退路上的水源，恢复干燥原路')
        for _ in range(3):
            if dry_footing(ex, dest, SOLID_SUPPORT):
                return True
            sleep(0.2)
    blocks = _read(ex, probes)
    wet = [p for p in (dest, _up(dest)) if bare(blocks.get(p, {}).get('name')) == 'water']
    if not wet:
        return True
    # Without an empty bucket only a source cell can be replaced by a block; a flow with its
    # source out of reach would refill and must stay a clean refusal.
    if any(not _water_source(blocks.get(p)) for p in wet):
        return False
    state.refresh_inventory(ex.client)
    if state.count(_BUILDING_BLOCK) < len(wet):
        return False
    for cell in wet:
        state.refresh_inventory(ex.client)
        pick = mine_plug_pick(state)
        st = state.refresh_status(ex.client, max_age_s=0)
        if pick is None or not st.get('pos') or not _can_place_from(ex, st, cell):
            return dry_footing(ex, dest, SOLID_SUPPORT)
        yield from _place(ex, state, st, cell)
        card_hit('C-1574', '无空桶时用垫块替换封口矿道退路上的水源')
        with track_local_mutation(ex, state, cell, kind='dig', dimension='overworld'):
            result = ex.dig(list(cell), tool=pick, collect=False, stop_on=('hurt', 'death'), retries=0)
        yield rec('dig', result, pos=list(cell), reason='mine_shelter_dry_retreat')
        if (result.get('interrupted_by') or result.get('dimension_changed')
                or not is_open_air_block(_read(ex, (cell,))[cell])):
            raise Replan('清理封口矿道退路水源后未确认挖开')
    return dry_footing(ex, dest, SOLID_SUPPORT)


def _move_inside(ex, state, info, dest):
    if not dry_footing(ex, dest, SOLID_SUPPORT):
        yield from _clear_wet_retreat(ex, state, dest)
        if not dry_footing(ex, dest, SOLID_SUPPORT):
            raise Replan('回封口矿道的原路不再干燥可站')
    pos = [dest[0] + 0.5, float(dest[1]), dest[2] + 0.5]
    result = ex.move_to(pos=pos, rng=0, timeout=5, retries=0, stop_on=('hurt', 'death'))
    yield rec('move_to', result, pos=pos)
    st = state.refresh_status(ex.client, max_age_s=0)
    if (state.world_scope() != info['scope'] or result.get('interrupted_by') or not st.get('pos')
            or block_cell(st['pos']) != dest or st.get('on_ground') is not True):
        raise Replan('未确认沿封闭矿道回到原路')


def open_mine_shelter(ex, state, info, *, shallow_exit=False):
    root, scope = info['pos'], info['scope']
    surface = info.get('surface_shelter')
    if surface is None:
        memo = memo_for(state)
        rear = memo.mine_shelter_exit(scope, root)
        if not rear:
            raise Replan('缺少矿道封口的已记录出口')
    if not shallow_exit:
        state.set_sealed_shelter({**info, 'opening': True})
    here = block_cell(state.pos)
    while here != root:
        here = info['mine_cells'][here]
        yield from _move_inside(ex, state, info, here)
    if surface is not None:
        # The original hatch can be vertical or an alcove; use its own exit plan.
        state.set_sealed_shelter(surface)
        return surface
    tread = info['exit_cells'][0]
    floor, head = _up(tread, -1), _up(tread)
    materials = info['exit_plan'].get('materials', {})
    exit_blocks = _read(ex, (floor, tread, head))
    if (not _is_solid_stable(exit_blocks[floor]) or not all(
        is_open_air_block(exit_blocks[p])
        or (p in rear and bare(exit_blocks[p].get('name')) == materials.get(p, _BUILDING_BLOCK))
        for p in (tread, head)
    )):
        raise Replan('记录的上行出口不再干燥可通行')
    plugs = rear if shallow_exit or info.get('retreat') else info['exit_plan']['seal_cells']
    for cell in reversed(plugs):
        block = _read(ex, (cell,))[cell]
        if is_open_air_block(block):
            continue  # May have been opened before a preemption.
        if bare(block.get('name')) != materials.get(cell, _BUILDING_BLOCK) or is_protected_cell(cell):
            raise Replan('记录的矿道封口材料已变化，不拆未知块')
        state.refresh_inventory(ex.client)
        pick = mine_plug_pick(state)
        st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or not st.get('pos') or block_cell(st['pos']) != root
                or not can_reach_block(ex, st, cell)):
            raise Replan('返回矿道出口时站位或视线变化')
        if shallow_exit:
            if not shallow_mine_exit_ready(state, st, info) or not pick:
                raise Replan('矿道浅停撤离前站位、敌情或镐耐久已变化')
            # Once unsealing starts, resume the normal uphill retreat on interruption.
            info = {**info, 'opening': True, 'retreat': True}
            state.set_sealed_shelter(info)
            shallow_exit = False
            card_hit('C-1279', '浅层封口下探受阻，安全拆除上行封口避免原地重封')
        if pick is None:
            # Only dismantle the verified plug; no harvest is needed to leave.
            pick = 'hand'
            card_hit('C-1083', '无可用镐，不换主手拆已核验的矿道封口')
        elif pick not in STONE_OR_BETTER_PICKS:
            card_hit('C-1083', f'以 {pick} 拆已核验的矿道封口')
        with track_local_mutation(ex, state, cell, kind='dig', dimension='overworld'):
            result = ex.dig(list(cell), tool=pick, collect=False, stop_on=('hurt', 'death'), retries=0)
        yield rec('dig', result, pos=list(cell))
        if result.get('interrupted_by') or not is_open_air_block(_read(ex, (cell,))[cell]):
            raise Replan('矿道出口拆除未确认')
    memo.record_mine_shelter_exit(scope, root, (), reopened=not info.get('retreat'))
    if info.get('retreat'):
        _avoid_reseal(state, root)
    state.set_sealed_shelter(None)


def mine_shelter_retreat(state, st):
    return bool(is_mine_night_window(st) and st.get('pos') and memo_for(state).is_blocked(
        st['pos'], category='mine_shelter', error_code='unsafe_enclosure'))


def _lenient_unconfirmed(block):
    name = bare((block or {}).get('name'))
    return not name or name in ('occluded', 'unknown')


def _lenient_scan(ex, state, cuts):
    """Read one candidate column and every face; force so an earlier read cannot veto."""
    boundary = {(x + dx, y + dy, z + dz) for x, y, z in cuts for dx, dy, dz in _LENIENT_FACES}
    return mining_blocks(ex, (*cuts, *sorted(boundary.difference(cuts))), state=state, force=True)


def _lenient_hazard(blocks, cuts, *, protected=(), sealed_air=None):
    """Veto observed hazards; a sealed step also distinguishes its own air from a cave."""
    if any(cell in protected for cell in cuts):
        return True
    for cell in cuts:
        if is_protected_cell(cell):
            return True
        block = blocks.get(cell) or {}
        name = bare(block.get('name'))
        if _lenient_unconfirmed(block):
            continue
        if name in OPEN_AIR:
            if sealed_air is not None and cell not in sealed_air:
                return True
            continue
        if (matches_fluid(block) or name in _LENIENT_FIRE or block.get('diggable') is False
                or (sealed_air is not None and name not in _LENIENT_ROCK)):
            return True
    for cell, block in blocks.items():
        if _lenient_unconfirmed(block):
            continue
        name = bare(block.get('name'))
        if matches_fluid(block) or name in _LENIENT_FIRE or is_protected_cell(cell):
            return True
        if sealed_air is not None:
            if cell not in cuts and not (cell in sealed_air and name in OPEN_AIR) and not _closed_mine_face(block):
                return True
        elif name not in OPEN_AIR and block.get('diggable') is False:
            return True
    if sealed_air is not None:
        return False  # The boundary check above covered known support; recheck it after cutting.
    support = blocks.get(_up(cuts[0], -1)) or {}
    return not _lenient_unconfirmed(support) and bare(support.get('name')) not in SOLID_SUPPORT


def _lenient_cut_ready(blocks, cuts):
    """Require at least one read rock/dirt cut or one unconfirmed cut before spending a pick."""
    for cell in cuts:
        block = blocks.get(cell) or {}
        name = bare(block.get('name'))
        if _lenient_unconfirmed(block) or name in SOLID_SUPPORT or name in _SOFT_DIG_BLOCKS:
            return True
    return False


def _lenient_confirmed(blocks, cuts):
    """True when mine_step's strict column check has every cell it needs already read."""
    structural = (*cuts, _up(cuts[0], -1), _up(cuts[-1]))
    if any(bare((blocks.get(cell) or {}).get('name')) in ('', 'occluded') for cell in structural):
        return False
    return all(bare((block or {}).get('name')) for block in blocks.values())


def _lenient_direct_step(ex, state, landing, cuts, blocks, *, picks, guard, after_dig, after_step,
                         protected, sealed_air):
    """Dig an unconfirmed column with the same dig/move primitives, then verify the stance."""
    hp, hurt_at = state.st.get('health', 20), state.last_hurt_at
    scope, connection, epoch = state.world_scope(), state.connection_epoch, ex._preempt_epoch

    def check_safety(status):
        if (state.world_scope() != scope or state.connection_epoch != connection or ex._preempt_epoch != epoch
                or (state.safety_intent or {}).get('severity') == 'urgent'
                or state.last_hurt_at > hurt_at or status.get('health', 20) < hp):
            raise Replan('封口下阶被安全抢占、受击或切换会话')

    committed = False
    for cell in reversed(cuts):
        if committed:
            blocks = _lenient_scan(ex, state, cuts)
        if _lenient_hazard(blocks, cuts, protected=protected, sealed_air=sealed_air() if sealed_air else None):
            if committed:
                raise MineStepUnsafe('cut', '宽松下阶开凿中读到危险方块或外部空腔')
            return None
        block = blocks.get(cell) or {}
        name = bare(block.get('name'))
        if not _lenient_unconfirmed(block):
            if name in OPEN_AIR:
                continue
            if name not in SOLID_SUPPORT and name not in _SOFT_DIG_BLOCKS:
                if committed:
                    raise MineStepUnsafe('cut', f'宽松下阶开凿中遇到不在石/土白名单的 {name}')
                return None
        status = state.refresh_status(ex.client, max_age_s=0)
        if sealed_air is not None:
            check_safety(status)
            # The exposed cut itself must be rock/dirt, even if a wall on its far side is unread.
            # Keep the action local: /dig may path to a target the bot cannot reach from here.
            if name not in _LENIENT_ROCK or not can_reach_block(
                ex, status, cell, passable=OPEN_AIR, reject_waterlogged=True, cache=blocks,
            ):
                if committed:
                    raise Replan('未确认下一开凿格是原地可达的岩土')
                return None
        tool = next((pick for pick in PICKAXE_ORDER if pick in picks and state.count(pick)), None)
        if tool is None:
            if committed:
                raise MineStepUnsafe('budget', '宽松下阶开凿中镐已不可用')
            return None
        if guard is not None:
            guard(status, cell, cuts)
        if not committed:
            if sealed_air is not None:
                card_hit("C-1585", "封口四向严格下阶未确认，选择岩土方向直接开凿")
            else:
                card_hit("C-1554", "四向下阶只有未确认读格，挑石/土方向直接开凿")
        try:
            with track_local_mutation(ex, state, cell, kind='dig',
                                      dimension=str(state.st.get('dimension') or 'overworld')):
                result = ex.dig(list(cell), collect=False, tool=tool, stop_on=('hurt', 'death'), retries=0)
        except Replan:
            if committed or sealed_air is not None:
                raise
            return None
        yield rec('dig', result, pos=list(cell), reason='lenient_descent_step')
        committed = True
        if result.get('interrupted_by') or result.get('dimension_changed'):
            raise Replan('宽松下阶开凿被中断或切换维度')
        if sealed_air is not None:
            check_safety(state.st)
        if after_dig is not None and (yield from after_dig()):
            return _LENIENT_STOP
    status = state.refresh_status(ex.client, max_age_s=0)
    if sealed_air is not None:
        check_safety(status)
        blocks = _lenient_scan(ex, state, cuts)
        if (_lenient_hazard(blocks, cuts, protected=protected, sealed_air=sealed_air())
                or _lenient_unconfirmed(blocks.get(_up(landing, -1)))
                or any(not is_open_air_block(blocks.get(cell) or {}) for cell in cuts)):
            raise Replan('下阶前读到危险方块、外部空腔或未确认承重与净空')
    if guard is not None:
        guard(status, None, cuts)
    dest = list(foot_center(landing))
    result = ex.move_to(pos=dest, rng=0, timeout=4.0, retries=0, stop_on=('hurt', 'death'))
    yield rec('move_to', result, pos=dest, reason='lenient_descent_step')
    if result.get('interrupted_by') or result.get('dimension_changed'):
        raise Replan('宽松下阶移动被中断或切换维度')
    status = state.refresh_status(ex.client, max_age_s=0)
    if sealed_air is not None:
        check_safety(status)
        if (status.get('on_ground') is not True or not status.get('alive', True)
                or status.get('ready') is not True or status.get('in_vehicle')):
            raise Replan('封口下阶后未确认仍在干燥站稳状态')
    if (not status.get('pos') or block_cell(status['pos']) != landing
            or any(status.get(flag) for flag in ('in_water', 'submerged', 'in_lava', 'on_fire'))
            or status.get('health', 20) < hp or state.last_hurt_at > hurt_at):
        raise Replan('宽松下阶后未确认到位、干燥或安全')
    if after_step is not None:
        after_step(status)
    return landing


def lenient_descent_step(
    ex, state, origin, *, protected=(), visited=(), directions=CARDINALS,
    allowed_picks=STONE_OR_BETTER_PICKS, sealed_air=None, after_dig=None, after_step=None,
    guard=None, ground_cover=True, explicit_pick=True,
):
    """C-1554: strict four-way probes only lacked evidence, so cut one read rock/dirt step.

    A direction is admitted only when every read cell is non-hazardous; fluid, fire,
    protected cells and undiggable reads still refuse it, and a read support below the
    landing must be load-bearing. Unconfirmed reads are the uncertainty this path admits.
    When sealed_air supplies the current registered interior, cut only locally read rock/dirt
    and keep unregistered air out of both the cuts and their enclosing faces.
    """
    x, y, z = origin
    picks = frozenset(allowed_picks)
    if not picks:
        return None
    for dx, dz in directions:
        landing = (x + dx, y - 1, z + dz)
        if (landing[0], landing[2]) in visited:
            continue
        cuts = (landing, _up(landing), _up(landing, 2))
        if any(cell in protected for cell in cuts):
            continue
        blocks = _lenient_scan(ex, state, cuts)
        if _lenient_hazard(blocks, cuts, protected=protected, sealed_air=sealed_air() if sealed_air else None):
            continue
        if sealed_air is not None:
            if not any(bare((blocks.get(c) or {}).get('name')) in _LENIENT_ROCK for c in cuts):
                continue
        elif not _lenient_cut_ready(blocks, cuts):
            continue
        step_picks = picks
        for cell in cuts:
            if required := required_picks_for_ore(bare((blocks.get(cell) or {}).get('name'))):
                step_picks = step_picks.intersection(required)
        if not step_picks:
            continue
        if sealed_air is not None or not _lenient_confirmed(blocks, cuts):
            landing = yield from _lenient_direct_step(
                ex, state, landing, cuts, blocks, picks=step_picks, guard=guard,
                after_dig=after_dig, after_step=after_step, protected=protected, sealed_air=sealed_air,
            )
            if landing is _LENIENT_STOP:
                return None
            if landing is not None:
                return landing
            continue
        committed = False

        def before_action(status, cell, *, _cuts=cuts):
            nonlocal committed
            if guard is not None:
                guard(status, cell, _cuts)
            if _lenient_hazard(_lenient_scan(ex, state, _cuts), _cuts, protected=protected):
                raise MineStepUnsafe('cut', '宽松下阶方向在开凿或落地前读到流体、火、保护区或不可挖方块')
            if cell is not None and not committed:
                card_hit("C-1554", "四向下阶只有未确认读格，挑石/土方向直接开凿")
                committed = True

        try:
            dest, _ = yield from mine_step(
                ex, state, landing, allowed_picks=step_picks, plug_caves=False,
                after_dig=after_dig, after_step=after_step, before_action=before_action,
                strict=True, ground_cover=ground_cover, explicit_pick=explicit_pick,
            )
        except MineStepUnsafe as err:
            if committed or err.stage != 'cut':
                raise
            continue
        if dest is not None:
            return landing
    return None


def mine_enclosed_branch(
    ex, state, info, *, ores, picks, deadline=None, level_only=False, descent_only=False, before_pickup=None,
    lenient_descent=False, diamond_count=None,
):
    """Mine enclosed ore, optionally extending the reversible stair without reopening the shelter."""
    st = state.refresh_status(ex.client, max_age_s=0)
    exit_uses = info['exit_pick_uses']
    reserve = exit_uses + 1
    protected = info.get('stair_reserved', frozenset()) | set(info.get('work_stations', {}).values())
    state.refresh_inventory(ex.client)
    allowed = _picks(state, reserve, picks)

    def ready(st):
        return mine_work_ready(state, st, info, picks, client=ex.client,
                               branch=level_only or descent_only, descent=descent_only)

    def has_budget():
        return deadline is None or monotonic() < deadline

    def check_budget():
        if not has_budget():
            raise Replan('本趟封口支道作业预算已用完')

    def quota_met():
        return diamond_count is not None and state.count('diamond') >= diamond_count

    if (info.get('pending_cut') is not None
            and not any(info.get(k) for k in ('opening', 'building', 'retreat', 'refuge_only'))
            and not (shelter_hazard(state, st) or mine_shelter_hazard(state, st, info))):
        plugged = yield from repair_mine_cut(ex, state, info)
        card_hit('C-1187', '开工时清理上批遗留的矿道开凿记录')
        if plugged:
            return True  # Stop this batch after sealing a breach, as for an in-flight cut.
        st = state.st
    if not ready(st):
        raise Replan('当前不宜继续开挖封口矿段')
    start = block_cell(st['pos'])
    ore_y = start[1]
    diamond_descent = diamond_count is not None and _SEALED_DIAMOND_Y < ore_y
    deepening = diamond_descent and ore_y <= _DIAMOND_DESCENT_START_Y
    if not check_mine_seals(ex, state, info):
        raise Replan('已记录的矿道封口不再完好')
    repairs_before = len(info['breach_plugs'])
    size_before = len(info['mine_cells'])
    cut_picks = allowed
    boundary_blocked = False
    return_blocked = False
    mined = 0

    def candidate(cell, *, descending=False):
        st = state.st
        if (is_protected_cell(cell) or _up(cell) in info['mine_cells']
                or cell in info['exit_cells'] or _up(cell) in info['exit_cells']
                or cell in info['exit_plan']['seal_cells'] or cell in info['breach_plugs'] or cell in protected
                or not can_reach_block(ex, st, cell)):
            return False
        block, foreign = _boundary_open(ex, cell, info['work_air'])
        return (not foreign
                and (descending or ore_y <= cell[1] <= ore_y + 1 or bare(block.get('name')) in DIAMOND_ORES)
                and any(p in info['work_air'] for p in _faces(cell)))

    def prepare_branch_picks(cuts):
        nonlocal cut_picks
        check_budget()
        yield from ()  # Read-only implementation of the fishbone pick preparation hook.
        names = [bare(block.get('name')) for block in _read(ex, cuts).values() if not is_open_air_block(block)]
        if any(name in DIAMOND_ORES for name in names):
            return None  # A corridor cut must not destroy a diamond target.
        state.refresh_inventory(ex.client)
        # Budget only the remaining solid cells in this corridor, never projected branch length.
        uses = exit_uses + len(names)
        cut_picks = _picks(state, uses, picks)
        if (names and all(name in CONSERVATION_BLOCKS for name in names) and 'stone_pickaxe' not in cut_picks
                and (stone := _picks(state, uses, _STONE_PICK))):
            # The guarded terrain cut already prefers the cheap named tool for this material.
            cut_picks |= stone
            card_hit('C-646', '封口矿段的普通岩层放行石镐，保留铁级镐采钻')
        return cut_picks or None

    def before_cut(cell, *, descending=False):
        check_budget()
        # A previous guard can precede an equip/validation failure without actually digging.
        yield from repair_mine_cut(ex, state, info)
        state.refresh_inventory(ex.client)
        st = state.refresh_status(ex.client, max_age_s=0)
        if not mine_work_safe(state, st, info, client=ex.client, descent=descent_only):
            raise Replan('敌情、血量或补粮变化，暂停支线开挖')
        if not ready(st) or not cut_picks.issubset(_picks(state, reserve, cut_picks)):
            return False  # Stop this sweep before it spends the seal or exit reserve.
        if not candidate(cell, descending=descending):
            raise MineStepUnsafe('cut', '封口支线的开凿面不再隔绝外部空腔')
        info['pending_cut'] = cell
        state.set_sealed_shelter(info)

    def before_move(st, dest):
        nonlocal boundary_blocked
        check_budget()
        if state.world_scope() != info['scope'] or not st.get('pos') or not mine_work_safe(
            state, st, info, client=ex.client,
        ):
            raise Replan('矿道移动前封口作业条件已失效')
        here = block_cell(st['pos'])
        if here not in info['mine_cells']:
            boundary_blocked = True
            card_hit('C-1189', '起点不在已核验封口矿段，停止当前方向步进')
            raise _MineBoundaryBlocked('cut', '矿道移动须留在已核验的封闭段')
        dx, dz = dest[0] - here[0], dest[2] - here[2]
        distance = abs(dx) + abs(dz)
        if diamond_count is not None and dest[1] <= _SEALED_DIAMOND_Y and distance > 1:
            # A long rib return may only cross its own recorded, dry treads.
            if dest[1] != here[1] or (dx and dz):
                raise _MineBoundaryBlocked('move', '深层支道只沿同层直巷回到脊柱')
            treads = tuple((here[0] + i * (dx // distance), here[1], here[2] + i * (dz // distance))
                           for i in range(1, distance + 1))
            if any(t not in info['mine_cells'] for t in treads):
                raise _MineBoundaryBlocked('move', '深层支道回程包含未登记踏格')
            blocks = _read(ex, (_up(t, h) for t in treads for h in (-1, 0, 1)))
            if not all(dry_footing(ex, t, SOLID_SUPPORT, blocks=blocks) for t in treads):
                raise _MineBoundaryBlocked('move', '深层支道回程不再干燥可站')
            return
        clearance = (dest, _up(dest))
        missing = tuple(cell for cell in clearance if cell not in info['work_air'])
        if not missing:
            return

        # Admit both halves provisionally so they don't count as breaches of each other.
        work_air = info['work_air'] + missing
        if (dest[1] != here[1] or abs(dest[0] - here[0]) + abs(dest[2] - here[2]) != 1
                or any(c in info['exit_plan']['seal_cells'] or c in info['breach_plugs'] for c in clearance)
                or not dry_footing(ex, dest, SOLID_SUPPORT)
                or any(foreign or not is_open_air_block(block)
                       for block, foreign in (_boundary_open(ex, c, work_air) for c in clearance))):
            boundary_blocked = True
            card_hit('C-1189', '封口矿段边界未核验，停止当前方向步进')
            card_hit('C-1187', '未登记的矿道前格不安全，放弃当前支道')
            raise _MineBoundaryBlocked('cut', '矿道前格未核验封闭')
        info['work_air'] = work_air
        state.set_sealed_shelter(info)
        card_hit('C-1187', '补登迟到的同层封闭空气格后继续掘进')

    def guarded(flow):
        with closing(flow):
            while True:
                here = block_cell(state.pos)
                try:
                    step = next(flow)
                except StopIteration as done:
                    yield from repair_mine_cut(ex, state, info)
                    return done.value
                if step['op'] == 'move_to':
                    st = state.refresh_status(ex.client, max_age_s=0)
                    dest = block_cell(step['pos'])
                    if (st.get('pos') and block_cell(st['pos']) == dest and st.get('on_ground') is True
                            and state.world_scope() == info['scope'] and dest not in info['mine_cells']
                            and here in info['mine_cells'] and dest[1] == here[1]
                            and abs(dest[0] - here[0]) + abs(dest[2] - here[2]) == 1
                            and dest in info['work_air'] and _up(dest) in info['work_air']):
                        info['mine_cells'][dest] = here
                        state.set_sealed_shelter(info)
                        card_hit('C-646', '在前后封口内确认鱼骨支线落脚')
                if (step['op'] == 'dig' and bare((step.get('result') or {}).get('dug')) in DIAMOND_ORES
                        and not ore_y <= step['pos'][1] <= ore_y + 1):
                    card_hit('C-1603', '封口矿道顺采非工作层贴道钻石')
                yield step
                if step['op'] == 'dig' and (yield from repair_mine_cut(ex, state, info)):
                    return None

    def mine_hits(*, blocks=None, candidates=(), eligible_ores=ores):
        nonlocal cut_picks
        cut_picks = _picks(state, reserve, picks)
        max_mine = 4 if diamond_count is None else min(4, diamond_count - state.count('diamond'))

        def prepare_ore(cell):
            if quota_met():
                return False  # One ore can supply several diamonds with Fortune.
            if before_pickup is not None:
                yield from before_pickup()
            return (yield from before_cut(cell))

        return (yield from guarded(mine_reachable_ores_and_record(
            ex, state, eligible_ores=eligible_ores, allowed_picks=cut_picks, before_dig=prepare_ore, max_mine=max_mine,
            blocks=blocks, candidates=candidates, skip_ore=(lambda cell: not candidate(cell)) if blocks else None,
            in_place_hostile_safe=lambda status: not _night_mine_hostile_blocker(state, status, ex.client, 12.0),
        ))) or 0

    def credit_local_redstone():
        # C-1532: redstone shares the deep mine levels; a recorded face beside this tread is
        # free stock for the compass/bullseye/crafter chain. The radar already memoed it.
        if state.count('redstone') >= REDSTONE_STOCK_TARGET:
            return
        candidates = tuple(query_harvestable_memo_ores(
            state, ('redstone_ore',), dimension='overworld', max_dist=DIG_EYE_REACH, origin=state.st,
        ))
        if not candidates:
            return
        before = state.count('redstone')
        try:
            yield from guarded(mine_reachable_ores_and_record(
                ex, state, candidates=candidates,
                eligible_ores=('redstone_ore', 'deepslate_redstone_ore'),
                allowed_picks=_picks(state, reserve, picks), before_dig=before_cut,
                skip_ore=lambda cell: not candidate(cell), max_mine=1, collect_on_dig='redstone',
                in_place_hostile_safe=lambda status: not _night_mine_hostile_blocker(state, status, ex.client, 12.0),
            ))
        except MineStepUnsafe:
            # An optional side face must not abort the batch that was dispatched for diamonds.
            card_hit('C-1532', '近旁红石面未通过封口复核，保留矿段继续主目标')
            yield from repair_mine_cut(ex, state, info)
        if state.count('redstone') > before:
            card_hit('C-1532', f'封口矿道就地顺采红石，库存 {state.count("redstone")}')

    def credit_local_iron():
        if before_pickup is None or block_cell(state.pos)[1] > SHELTER_DESCENT_Y:
            return
        # This is a single exposed in-place side ore, not a second prospect or vein walk.
        iron_ores = ('iron_ore', 'deepslate_iron_ore')
        blocks = ex.client.find_blocks(types=list(iron_ores), radius=4, limit=6).get('blocks') or ()
        if not blocks:
            return
        iron_before = state.count('raw_iron')
        yield from guarded(mine_reachable_ores_and_record(
            ex, state, blocks=blocks, eligible_ores=iron_ores, allowed_picks=_picks(state, reserve, picks),
            before_dig=before_cut, skip_ore=lambda cell: not candidate(cell), max_mine=1,
            in_place_hostile_safe=lambda status: not _night_mine_hostile_blocker(state, status, ex.client, 12.0),
        ))
        if (received := state.count('raw_iron') - iron_before) > 0:
            card_hit('C-1343', f'原 C-1330：封口钻井同层顺采并实收粗铁 {received}')

    def mine_branch(*, deep=False):
        nonlocal return_blocked
        try:
            if deep:
                return (yield from mine_deep_branches())
            hits = yield from branch_from(block_cell(state.pos), info['heading'])
        except _MineBoundaryBlocked:
            if deep:
                raise  # A vetoed deep return is not proof that the mine face is exhausted.
            # Straight corridors handle this locally; a vetoed return to the spine ends the batch.
            return_blocked = True
            card_hit('C-1189', '回脊柱的落点未核验，结束本批封口支道')
            return 0
        return (yield from harvest_branch_hits(hits))

    def harvest_branch_hits(hits):
        if not hits:
            return 0
        blocks = _read(ex, map(tuple, hits))
        return (yield from mine_hits(candidates=((bare(b.get('name')), c) for c, b in blocks.items())))

    def branch_from(node, heading, progress=None):
        deep = progress is not None
        return (yield from guarded(branch_mine_level(
            ex, state, level_y=node[1], target_ores=ores, collect_bonus=False, allowed_picks=allowed,
            max_length=DEEP_DIAMOND_RIB_LENGTH if deep else 5, scan_stride=1, scan_radius=5,
            rib_spacing=DEEP_DIAMOND_RIB_SPACING, prepare_picks=prepare_branch_picks,
            skip_target=lambda cell: not candidate(cell), before_dig=before_cut, before_move=before_move,
            track_primary_shaft=False, heading_override=heading, interior_air=info['work_air'],
            progress=progress, on_rib_complete=mark_deep_diamond_rib if deep else None,
        )))

    def rejoin_deep_node(node):
        nx, y, nz = node
        while (here := block_cell(state.pos)) != node:
            parent = info['mine_cells'].get(here)
            if (parent is None or parent[1] != y
                    or abs(parent[0] - nx) + abs(parent[2] - nz) >= abs(here[0] - nx) + abs(here[2] - nz)):
                raise Replan('深层支道未确认返回同层鱼骨节点的原路')
            before_move(state.st, parent)
            yield from _move_inside(ex, state, info, parent)

    def mine_deep_branches():
        node = block_cell(state.pos)
        heading = info.get('diamond_branch_heading', info['heading'])
        tried = set()
        spine = {node}
        treads_before = len(info['mine_cells'])
        progress = BranchProgress()
        mined = 0
        while progress.dug_blocks < DEEP_DIAMOND_MIN_CUTS and not quota_met():
            check_budget()
            if not ready(state.st):
                raise Replan('深层鱼骨的镐耐久或封口作业条件不足，保留支道')
            if not check_mine_seals(ex, state, info):
                raise Replan('深层支道开挖前原避难所封口已变化')
            hits = yield from branch_from(node, heading, progress)
            if hits and len(info['breach_plugs']) == repairs_before:
                harvested = yield from harvest_branch_hits(hits)
                mined += harvested
                if quota_met():
                    return mined
                if len(info['breach_plugs']) != repairs_before:
                    return mined
                if not harvested:
                    raise Replan('深层鱼骨已见钻矿但未能安全开采，保留矿面')
                # After a partial vein, resume the same rib or spine advance.
                yield from rejoin_deep_node(node)
                continue
            if len(info['breach_plugs']) != repairs_before:
                return mined
            end = block_cell(state.pos)
            dx, dz = heading
            next_node = (node[0] + dx * DEEP_DIAMOND_RIB_SPACING, node[1],
                         node[2] + dz * DEEP_DIAMOND_RIB_SPACING)
            if end == next_node and end not in spine:
                spine.add(end)
                node = end
                tried.clear()
                info['diamond_branch_heading'] = heading
                state.set_sealed_shelter(info)
                continue
            if end != node:
                # A short spine does not authorize a new, too-close rib.
                yield from rejoin_deep_node(node)
            tried.add(heading)
            heading = next((d for d in (progress.turn, *CARDINALS) if d is not None and d not in tried
                            and (node[0] + DEEP_DIAMOND_RIB_SPACING * d[0], node[1],
                                 node[2] + DEEP_DIAMOND_RIB_SPACING * d[1]) not in spine), None)
            if heading is None:
                break
        if progress.dug_blocks < DEEP_DIAMOND_MIN_CUTS:
            if (not mined and not progress.dug_blocks and len(info['mine_cells']) == treads_before
                    and ready(state.st) and _picks(state, exit_uses + 2, picks)):
                # Preserve the shared dead-end verdict only for wholly unproductive workings.
                info['mining_exhausted'] = True
                state.set_sealed_shelter(info)
            raise EnvBlocked(f'深层鱼骨无可核验的安全延伸，仅实挖 {progress.dug_blocks}/{DEEP_DIAMOND_MIN_CUTS} 格',
                             missing_predicate='covered_mining_face', searched_volume='深层封口鱼骨',
                             wake_on='cell_or_inventory_changed')
        return mined

    def mine_nearby():
        blocks = ex.client.find_blocks(types=list(ores), radius=5, limit=32).get('blocks') or ()
        return (yield from mine_hits(blocks=blocks))

    def all_descent_directions_wet(origin):
        x, y, z = origin
        columns = [
            {(x + dx, y + h, z + dz) for h in range(-3, 3)}
            | {(x + dx + sx, y + h, z + dz + sz) for h in (-1, 0, 1) for sx, sz in CARDINALS}
            for dx, dz in CARDINALS
        ]
        blocks = _read(ex, set().union(*columns))
        return all(any(matches_fluid(blocks[cell]) for cell in cells) for cells in columns)

    def descend_one(origin, target, stair_ores):
        nonlocal mined
        x, y, z = origin
        parent = info['mine_cells'][origin]
        if target is not None:
            forward = (x - parent[0], z - parent[2]) if parent and parent[1] == y + 1 else info['heading']
            directions = (forward, *(d for d in CARDINALS if d != forward))
        else:
            directions = CARDINALS
        def dry_lower_floor(landing):
            lower = _up(landing, -2)
            return _is_solid_stable(_read(ex, (lower,))[lower])

        strict_plugged = False
        for dx, dz in directions:
            landing = (x + dx, y - 1, z + dz)
            cuts = (landing, _up(landing), _up(landing, 2))
            if any(c in info['exit_plan']['seal_cells'] or c in info['breach_plugs']
                   or c in protected or _up(c) in info['mine_cells'] or _up(c) in info['exit_cells']
                   or is_protected_cell(c)
                   for c in cuts):
                continue
            if any(c in info['mine_cells'] for c in cuts):
                continue
            cut_ores = []
            for cell in cuts:
                block, foreign = _boundary_open(ex, cell, info['work_air'])
                name = bare(block.get('name'))
                if foreign or (name in stair_ores and name not in DIAMOND_ORES):
                    cut_ores = None
                    break
                if name in DIAMOND_ORES and can_reach_block(ex, state.st, cell):
                    cut_ores.append({'pos': cell, 'name': name})
            if cut_ores is None:
                continue
            if diamond_descent and not dry_lower_floor(landing):
                continue
            harvested = 0
            if cut_ores:
                try:
                    harvested = yield from mine_hits(blocks=cut_ores, eligible_ores=DIAMOND_ORES)
                except MineStepUnsafe as exc:
                    if exc.stage != 'cut' or info.get('pending_cut'):
                        raise
                    continue
                mined += harvested
                if quota_met() or len(info['breach_plugs']) != repairs_before:
                    return None
                if block_cell(state.pos) != origin:
                    raise Replan('采完阶梯钻矿后未留在原起步格')
            # Re-read all cuts. An unharvested diamond still vetoes this direction.
            cut_picks = yield from prepare_branch_picks(cuts)
            if not cut_picks:
                continue

            def after_dig():
                return True if (yield from repair_mine_cut(ex, state, info)) else None

            def before_action(st, cell):
                if cell is None:
                    if (not mine_work_safe(state, st, info, client=ex.client, descent=descent_only)
                            or not all(c in info['work_air'] for c in cuts)
                            or (descent_only and not check_mine_seals(ex, state, info))):
                        raise Replan('下阶前未确认封口矿段仍可安全作业')
                    if diamond_descent and not dry_lower_floor(landing):
                        raise MineStepUnsafe('cut', '下阶前第二格承重已变化，改试其他方向')

            def after_step(_st):
                info['mine_cells'][landing] = origin
                if target is not None:
                    info['descent_target_y'] = target
                state.set_sealed_shelter(info)
                if target is not None:
                    card_hit('C-980', '封口内安全下探一阶，记入黎明回程')
                else:
                    card_hit('C-967', '保留原封口和上行落点，确认深层矿道下阶')

            try:
                dest, plugged = yield from mine_step(
                    ex, state, landing, allowed_picks=cut_picks, plug_caves=False, known_air=info['work_air'],
                    before_dig=lambda cell: before_cut(cell, descending=True),
                    after_dig=after_dig,
                    before_action=before_action, after_step=after_step, strict=True, explicit_pick=descent_only,
                )
            except MineStepUnsafe as exc:
                if exc.stage != 'cut' or info.get('pending_cut'):
                    raise
                continue
            if dest is not None:
                if harvested:
                    card_hit('C-1603', '下阶切面钻石先采后下')
                return landing
            if plugged:
                strict_plugged = True
                break
        if not lenient_descent or strict_plugged:
            return None
        # The strict envelope failed; try a local rock/dirt cut, not a move into a cave.
        if not (lenient_picks := _picks(state, (info.get('exit_pick_uses') or 0) + _LENIENT_CUTS + 1, picks)):
            return None

        def lenient_direction_ok(dx, dz):
            landing = (x + dx, y - 1, z + dz)
            cuts = (landing, _up(landing), _up(landing, 2))
            return not any(
                c in info['exit_plan']['seal_cells'] or c in info['breach_plugs']
                or c in protected or c in info['mine_cells']
                or _up(c) in info['mine_cells'] or _up(c) in info['exit_cells']
                or is_protected_cell(c)
                for c in cuts
            )

        def lenient_guard(st, cell, cuts):
            check_budget()
            if not st.get('pos') or block_cell(st['pos']) != origin:
                raise Replan('宽松下阶前未确认仍在原起步格')
            if not mine_work_safe(state, st, info, client=ex.client, descent=descent_only) or not ready(st):
                raise Replan('敌情、血量或补粮变化，暂停支线开挖')
            if not check_mine_seals(ex, state, info):
                raise Replan('下阶前原避难所封口已变化')
            if cell is None:
                if not all(c in info['work_air'] for c in cuts):
                    raise Replan('下阶前未确认封口矿段仍可安全作业')
                return
            state.refresh_inventory(ex.client)
            if not lenient_picks.issubset(_picks(state, reserve, lenient_picks)):
                raise MineStepUnsafe('budget', '封口支线保留拆封耐久，停止开凿')
            info['pending_cut'] = cell
            state.set_sealed_shelter(info)

        def lenient_after_dig():
            cell = info['pending_cut']
            if (yield from repair_mine_cut(ex, state, info, allow_unconfirmed_boundary=True)):
                return True
            if cell not in info['work_air']:
                raise Replan('宽松下阶后未确认开凿格净空')

        def lenient_after_step(status):
            cell = block_cell(status['pos'])
            info['mine_cells'][cell] = origin
            if target is not None:
                info['descent_target_y'] = target
            state.set_sealed_shelter(info)
            if target is not None:
                card_hit('C-980', '封口内安全下探一阶，记入黎明回程')
            else:
                card_hit('C-967', '保留原封口和上行落点，确认深层矿道下阶')

        return (yield from lenient_descent_step(
            ex, state, origin, protected=protected,
            directions=tuple((dx, dz) for dx, dz in directions if lenient_direction_ok(dx, dz)),
            allowed_picks=lenient_picks, sealed_air=lambda: info['work_air'],
            after_dig=lenient_after_dig,
            after_step=lenient_after_step, guard=lenient_guard, explicit_pick=descent_only,
        ))

    def branch_from_blocked_end(origin, target, stair_ores):
        """Back off a few verified treads and open an unused lateral stair.

        Only the sealed diamond deepening path requires an observed fluid veto in
        every direction before it abandons its current origin.
        """
        root = tuple(info['pos'])
        parent = info['mine_cells'].get(origin)
        for _ in range(_RETREAT_BRANCH_TREADS):
            if parent is None or parent == root or not has_budget() or not ready(state.st):
                return None
            if not check_mine_seals(ex, state, info):
                return None
            try:
                fresh = state.refresh_status(ex.client, max_age_s=0)
                if (not fresh.get('pos') or block_cell(fresh['pos']) != parent
                        or fresh.get('on_ground') is not True or state.world_scope() != info['scope']):
                    if not mine_work_safe(state, fresh, info, client=ex.client, descent=descent_only):
                        return None
                    yield from _move_inside(ex, state, info, parent)
                landing = yield from descend_one(parent, target, stair_ores)
            except EnvBlocked:
                raise
            except Replan:
                card_hit('C-1510', '回退上级封口矿阶时原路或封口不再安全，放弃侧向分叉')
                return None
            if landing is not None:
                card_hit('C-1510', f'矿阶末端受阻，回退至 Y={parent[1]} 侧向新开封闭下阶')
                return landing, parent
            if quota_met():
                return None
            parent = info['mine_cells'].get(parent)
        return None

    # Spend a redstone face already beside the entry tread before any movement changes it.
    if before_pickup is not None and not full_without_pickup_stack(state, ('redstone',)):
        yield from credit_local_redstone()
    retreat_left = True
    if descent_only:
        origin = start
        stair_ores = DIAMOND_ORES.union(ores)
        steps = 0
        while origin[1] > SHELTER_DESCENT_Y and has_budget() and ready(state.st):
            if not check_mine_seals(ex, state, info):
                raise Replan('下探时原避难所封口已变化')
            if steps == 8:
                card_hit('C-1588', '封口下探超过旧八阶上限，同次派发继续搜索铁矿和下阶')
            ore_y = origin[1]
            if not full_without_pickup_stack(state, ('raw_iron',)) and (yield from mine_nearby()):
                return True
            if len(info['breach_plugs']) > repairs_before:
                break
            landing = yield from descend_one(origin, SHELTER_DESCENT_Y, stair_ores)
            if quota_met():
                break
            parent = origin
            if landing is None and retreat_left and len(info['breach_plugs']) == repairs_before:
                # A just-sealed breach already stops the batch; only a pre-blocked end retries.
                found = yield from branch_from_blocked_end(origin, SHELTER_DESCENT_Y, stair_ores)
                if found is not None:
                    landing, parent = found
                    retreat_left = False
            if landing is None:
                break
            if origin == start:
                card_hit('C-1338', '保留原封口，确认本批第一阶洞底下探落脚')
            record_mine_trail(state, list(map(foot_center, (parent, landing))), scope=info['scope'],
                              extend=True, shelter=True)
            origin = landing
            steps += 1
            state.refresh_inventory(ex.client)
        if len(info['breach_plugs']) > repairs_before:
            state.refresh_inventory(ex.client)
            card_hit('C-1338', '下探挖后发现破口，补封后停止本批')
            return True
        return bool(mined or origin != start)
    # Probe existing ore at each new tread, not five more horizontal cuts at every Y.
    at_diamond_depth = diamond_count is not None and start[1] <= _SEALED_DIAMOND_Y
    stair_in_progress = deepening or (not level_only and info.get('descent_target_y') is not None
                                      and _descent_target(state, info, start[1]) is not None)
    if stair_in_progress:
        mined = yield from mine_nearby()
    else:
        # A face discovered at the remembered endpoint takes priority over fresh corridor cuts.
        mined = (yield from mine_nearby()) if info.get('remembered_diamond_route') or at_diamond_depth else 0
        if not quota_met() and len(info['breach_plugs']) == repairs_before and (at_diamond_depth or not mined):
            mined += yield from mine_branch(deep=at_diamond_depth)

    if not mined and before_pickup is not None and not full_without_pickup_stack(state, ('raw_iron',)):
        yield from credit_local_iron()
    may_descend = not level_only and not quota_met() and (deepening or not mined) and not return_blocked and (
        len(info['breach_plugs']) == repairs_before and ready(state.st)
    )
    origin = block_cell(state.pos) if may_descend else start
    y = origin[1]
    target = _descent_target(state, info, y, diamond=diamond_descent) if may_descend else None
    diamond = ores == DIAMOND_ORES
    descent_blocked = False
    wet_stall = False
    if may_descend and (target is not None or (
            diamond and y > _SEALED_DIAMOND_Y and deep_sealed_mine(state, state.st))):
        max_descent_steps = (y - _SEALED_DIAMOND_Y + _RETREAT_BRANCH_TREADS if deepening else
                             _DIAMOND_DESCENT_BATCH_STEPS if diamond else 1)
        target_y = target if target is not None else _SEALED_DIAMOND_Y
        stair_ores = DIAMOND_ORES.union(ores)

        def can_continue_from(landing):
            return has_budget() and ready(state.st) and block_cell(state.pos) == landing

        for step in range(1, max_descent_steps + 1):
            landing = yield from descend_one(origin, target, stair_ores)
            if quota_met():
                break
            wet_stall = (landing is None and diamond_descent and len(info['breach_plugs']) == repairs_before
                         and all_descent_directions_wet(origin))
            if (landing is None and retreat_left and len(info['breach_plugs']) == repairs_before
                    and (not diamond_descent or wet_stall)):
                found = yield from branch_from_blocked_end(origin, target, stair_ores)
                if quota_met():
                    break
                if found is not None:
                    landing = found[0]
                    retreat_left = False
            if landing is None:
                descent_blocked = True
                break
            if deepening and step == 1:
                card_hit('C-1584', '矿段太浅，继续下探到 -54')
            if step == 2:
                card_hit('C-1154', '同一采钻批次确认第二级封口矿阶并登记回程')
            if landing[1] <= target_y:
                if (diamond_descent and has_budget() and ready(state.st)
                        and len(info['breach_plugs']) == repairs_before):
                    ore_y = landing[1]
                    mined += yield from mine_nearby()
                    if not quota_met() and len(info['breach_plugs']) == repairs_before:
                        mined += yield from mine_branch(deep=True)
                break
            if step == max_descent_steps or not has_budget():
                break
            if len(info['breach_plugs']) != repairs_before:
                break
            state.refresh_inventory(ex.client)
            if not can_continue_from(landing) or not check_mine_seals(ex, state, info):
                break
            ore_y = landing[1]
            mined += yield from mine_nearby()
            if (quota_met() or (mined and not deepening) or len(info['breach_plugs']) != repairs_before
                    or not can_continue_from(landing)):
                break
            origin = landing
    if (stair_in_progress and not deepening and not mined and len(info['breach_plugs']) == repairs_before
            and len(info['mine_cells']) == size_before):
        mined = yield from mine_branch()  # A blocked stair can still leave horizontal work.
    progress = mined or len(info['mine_cells']) > size_before or len(info['breach_plugs']) > repairs_before
    st = state.st
    if not progress and (not level_only or (
            boundary_blocked and state.world_scope() == info['scope'] and st.get('pos')
            and (return_blocked or block_cell(st['pos']) == start) and ready(st))):
        # Rewalking old ribs, including a vetoed return, did not create new work.
        if level_only:
            card_hit('C-1189', '封口支道碰到边界且无新进展，标记耗尽以免重走')
        if (diamond and not level_only and (descent_blocked or return_blocked) and ready(st)
                and block_cell(st['pos'])[1] > _SEALED_DIAMOND_Y):
            if diamond_descent and not wet_stall:
                return False  # Keep the current origin when water/lava did not rule out all four directions.
            info['shallow_descent_blocked'] = True
            card_hit('C-1279', '铁镐仍可工作但浅层封口下探无路，登记浅停而非矿段耗尽')
        else:
            info['mining_exhausted'] = True
        state.set_sealed_shelter(info)
    return bool(progress)
