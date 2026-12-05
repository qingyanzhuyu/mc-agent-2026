"""Reach a sealable own mine from the surface, or cut a bounded dry staircase."""
from itertools import pairwise
from math import dist, isfinite
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan, is_mine_night_window, is_night_shelter_window
from .base import Skill, failure, rec
from .camp_plan import is_protected_cell
from .diamond_camp import camp_route, diamond_camp, route_ready
from .field import settle_local_status
from .items import AIR, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, bare, is_open_air_block
from .mine_return import (
    _blocks_open_ceiling, _ceiling_cells, _dry_reentry_cells, _stair_edge, has_open_mine_ceiling, is_in_known_mine,
    record_mine_trail, recorded_mine_waypoints,
)
from .mine_shaft import saved_shaft_route, shaft_entry_cooling
from .mine_shelter import (
    BRANCH_PLUG_RESERVE, KIND as MINE_SHELTER, SHELTER_DESCENT_Y, MineSealUnavailable,
    _boundary_open, _picks, _read as _seal_blocks, _seal_plan, _solid_side, can_seal_mine, check_mine_seals,
    lenient_descent_step, mine_enclosed_branch, mine_shelter_retreat, mine_work_ready, mine_work_safe, seal_mine,
)
from .mining import (
    CARDINALS, SOLID_SUPPORT, MineStepUnsafe, _CLEAR_WITH_COVER, cuttable_ground_cover, dry_footing,
    matches_fluid, mine_step,
)
from .ore_tunnel import SHORT_IRON_ORES
from .mining_terrain import mining_blocks
from .nav import move_segmented
from .night_shelter import (
    BURY_MODE, DEEP_MINE_NO_FOOD_MINE_FLOOR, NightShelter, _NIGHT_MINE_FULL_BLOCKS, _is_solid_stable,
    _night_mine_hostile_blocker, hostile_clear, safe_for_night_work, shelter_at_stance, shelter_hazard,
    shelter_static_allowed,
)
from .night_mine_threat import isolated_night_mine_hostiles
from .ore_ledger import required_picks_for_ore
from .registry import register
from .shelter_site import camp_refuge_apron_footings
from .sightline import block_cell, foot_center
from .surface_return import confirmed_surface, remember_underground
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

_ENTRY_RADIUS = 48
_MAX_DROP = 8
_NEW_MINE_PLUGS = 2
_AIR = AIR - {'void_air'}
_FACES = (*((dx, 0, dz) for dx, dz in CARDINALS), (0, 1, 0), (0, -1, 0))
_UNSAFE_SURFACE = '下井前未确认当前位置是干燥的地表落脚格'
_UNSAFE_SURFACE_COOLDOWN_S = 30.0
_SURFACE_VOXEL_MAX_AGE_S = 60.0
SURFACE_MINE_ENTRY_DIRECTION = 'surface_mine_entry_direction'
_NO_SAFE_DIRECTION = '地表四向均未确认可安全开凿的下阶与拆封余量'
_ENTRY_CHUNK_COOLDOWN_S = 60.0
_NO_SEAL_KEY = 'night_mine_entry:no_seal'
_NO_SEAL_COOLDOWN_S = 120.0
_DIAMOND_ENTRY_MISS = 'night_mine_entry:diamond:no_seal'
_DESCENT_PAUSE_COOLDOWN_S = 45.0
_DESCENT_PAUSE_SEARCHED = '封口避难所下阶作业条件'
# C-1522: a ground box is only converted when the bot can pay for a sealed two-high
# stair head (six wall/roof blocks) and still keep a pick reserve for the descent.
_SURFACE_PIT_KIND = 'surface_box'
_SURFACE_PIT_MIN_HP = 18.0
_SURFACE_PIT_MIN_COBBLE = 64
_SURFACE_PIT_PICK_USES = 4
_SURFACE_PIT_RETRY_S = 20.0
_SURFACE_PIT_SEARCHED = '围盒四向墙、下阶与两格高封闭阶梯口'
_SIDE_POCKET_STEPS = 3
# Per-state (shelter world scope, shelter root cell) -> monotonic deadline. A refusal raised
# after one or two cuts must not be retried as soon as the shelter wake loop polls, whichever
# tread the bot currently stands on in that shelter.
_DESCENT_PAUSE_COOLDOWN: WeakKeyDictionary = WeakKeyDictionary()


def _descent_pause_key(state, info):
    if not info or not info.get('pos'):
        return None
    return (info.get('scope') or state.world_scope(), block_cell(info['pos']))


def _descent_pause_remaining(state, info):
    key = _descent_pause_key(state, info)
    book = _DESCENT_PAUSE_COOLDOWN.get(state) if key else None
    if not book:
        return 0.0
    now = monotonic()
    until = book.get(key, 0.0)
    if until <= now:
        book.pop(key, None)
        return 0.0
    return until - now


def _pause_descent(state, info):
    if key := _descent_pause_key(state, info):
        _DESCENT_PAUSE_COOLDOWN.setdefault(state, {})[key] = monotonic() + _DESCENT_PAUSE_COOLDOWN_S


def _entry_chunk(cell):
    return (cell[0] // 16, cell[2] // 16)


def _direction_block():
    return EnvBlocked(
        _NO_SAFE_DIRECTION, missing_predicate=SURFACE_MINE_ENTRY_DIRECTION,
        searched_volume='当前地表脚格相邻的四个下阶方向', wake_on='chunk_moved',
    )


def _up(cell, dy=1):
    x, y, z = cell
    return (x, y + dy, z)


def _safe(state, st):
    pos = st.get('pos')
    return (st.get('ready') is True and st.get('alive') is True and st.get('on_ground') is True
            and isinstance(pos, (list, tuple)) and len(pos) == 3
            and all(type(axis) in (int, float) and isfinite(axis) for axis in pos)
            and not st.get('dimension_changing') and not state.has_contact_fire(st)
            and (state.safety_intent or {}).get('severity') != 'urgent'
            and is_mine_night_window(st) and not shelter_hazard(state, st)
            and st.get('food', 0) >= 18
            and safe_for_night_work(state, st, clear_dist=12.0))


def _observed_unsafe_surface(state, cell):
    """Veto known bad terrain; unknown cells are still verified in run()."""
    view = state.terrain_view
    floor, head = _up(cell, -1), _up(cell)
    footing = ((floor, SOLID_SUPPORT), (cell, _CLEAR_WITH_COVER), (head, _CLEAR_WITH_COVER))
    names = view.prefetch_names((floor, cell, head), dimension='overworld') if view is not None else {}
    if any((name := names.get(pos)) is not None and name not in allowed for pos, allowed in footing):
        card_hit('C-1141', '区块段确认脚下承重或头顶净空不合格，拒绝派发下井')
        return True
    ceiling = _ceiling_cells(*cell)
    roof_names = view.prefetch_names(ceiling, dimension='overworld') if view is not None else {}
    if any(name is not None and _blocks_open_ceiling(name) for name in roof_names.values()):
        card_hit('C-1141', '区块段确认头顶不露天，拒绝派发下井')
        return True

    cache = voxel_cache_for(state)

    def cached_name(pos):
        return bare(cache.peek_block(pos, dimension='overworld', max_age_s=_SURFACE_VOXEL_MAX_AGE_S).get('name'))

    if (any(names.get(pos) is None and (name := cached_name(pos)) not in ('', 'occluded', 'unknown')
            and name not in allowed for pos, allowed in footing)
            or any(roof_names.get(pos) is None and (name := cached_name(pos)) not in ('', 'occluded', 'unknown')
                   and _blocks_open_ceiling(name) for pos in ceiling)):
        card_hit('C-1191', '区块段缺失，体素缓存确认站位或顶板不适合下井')
        return True
    return False


def _known_routes(state, st):
    shaft = saved_shaft_route(memo_for(state).get_mine_shaft())
    routes = {tuple(shaft)} if shaft else set()
    camp = diamond_camp(state)
    if camp is not None and route_ready(camp):
        routes.add(tuple(camp_route(camp)))
    for waypoints in recorded_mine_waypoints(state):
        route = tuple(map(block_cell, waypoints))
        if len(route) > 1 and len(set(route)) == len(route) and all(_stair_edge(a, b) for a, b in pairwise(route)):
            routes.add(route)
    nearby = [(dist(st['pos'], foot_center(route[0])), route) for route in routes if route[-1][1] < route[0][1]]
    return (route for distance, route in sorted(nearby, key=lambda row: (row[0], -len(row[1]), row[1]))
            if distance <= _ENTRY_RADIUS and not shaft_entry_cooling(state, route[0], dimension='overworld'))


def _sealable(ex, state, st, root, rear):
    if mine_shelter_retreat(state, {**st, 'pos': foot_center(root)}):
        return False
    try:
        _seal_plan(ex, state, root, rear)
    except Replan:
        return False
    return True


def _seal_prefix(ex, state, st, route):
    entry = route[0]
    if not has_open_mine_ceiling(ex, entry):
        return ()
    for i, (rear, root) in enumerate(pairwise(route), start=1):
        if not _dry_reentry_cells(ex, rear, (root,)):
            break
        if root[1] < entry[1] and _sealable(ex, state, st, root, rear):
            return route[:i + 1]
    return ()


def _enclosed_seal_prefix(ex, state, st, route):
    if not has_open_mine_ceiling(ex, route[0]):
        return ()
    for i, (rear, root) in enumerate(pairwise(route[:_MAX_DROP + 1]), start=1):
        if not _dry_reentry_cells(ex, rear, (root,)):
            break
        if root[1] >= route[0][1] or len(route) <= i + 1:
            continue
        if mine_shelter_retreat(state, {**st, 'pos': foot_center(root)}):
            continue
        try:
            air, uphill, downhill, sides, _, _ = _seal_plan(ex, state, root, rear)
        except MineSealUnavailable:
            continue
        if _remembered_interior(ex, route[i:], air, uphill, downhill, sides):
            return route[:i + 1]
    return ()


def _remembered_interior(ex, route, root_air, rear_seals, forward_seals, side_seals):
    """Prove the old downhill treads are wholly inside the proposed uphill seal."""
    if len(route) < 2:
        return None
    plugs = set(rear_seals + side_seals)
    air = set(root_air)
    for upper, lower in pairwise(route):
        air.update(_up(lower, dy) for dy in range(3 if upper[1] > lower[1] else 2))
    if air & plugs or not set(forward_seals) <= air:
        return None
    floors = {_up(cell, -1) for cell in route}
    envelope = {(x + dx, y + dy, z + dz) for x, y, z in air for dx, dy, dz in _FACES} - air - plugs
    blocks = _seal_blocks(ex, air | floors | envelope)
    if (not all(is_open_air_block(blocks[p]) for p in air)
            or not all(_solid(blocks[p]) for p in floors)
            or not all(_solid_side(blocks[p]) for p in envelope)):
        return None
    return tuple(sorted(air))


def pending_night_diamond(state):
    """Exact count is actionable only from the newly confirmed seal on the saved shaft."""
    info = state.get_sealed_shelter()
    if (info and state.is_in_sealed_shelter() and info.get('kind') == MINE_SHELTER
            and is_mine_night_window(state.st) and (count := info.get('remembered_diamond_count'))
            and state.count('diamond') < count):
        return count


def follow_remembered_diamond_shaft(ex, state, info, *, deadline, on_landing):
    """Walk exact dry treads within the confirmed seal; do not reopen it or use an off-route shortcut."""
    route = info.get('remembered_diamond_route', ())
    st = state.refresh_status(ex.client, max_age_s=0)
    if not route or not st.get('pos') or (here := block_cell(st['pos'])) not in route:
        return
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hurt_at, hp = state.last_hurt_at, state.hp
    if here != route[-1] and not _remembered_interior(
        ex, route, info['work_air'], info['exit_plan']['seal_cells'], (), (),
    ):
        current = state.get_sealed_shelter()
        if current is not None and current.get('scope') == scope and current.get('pos') == info['pos']:
            state.set_sealed_shelter({**current, 'opening': True, 'retreat': True})
            card_hit('C-1343', '原 C-1275：旧井封口后实测矿道隔绝失效，停止下阶并保留撤离')
        raise Replan('旧井内侧空气或岩壁在封口后发生变化，拒绝继续下井')

    def stance(expected):
        live = state.refresh_status(ex.client, max_age_s=0)
        if monotonic() >= deadline:
            raise Replan('旧井封口后采钻已用完本轮预算')
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.last_hurt_at > hurt_at
                or state.hp < hp or not live.get('pos') or block_cell(live['pos']) != expected
                or not check_mine_seals(ex, state, info)):
            raise Replan('旧井沿阶下探失去已核验封口、落脚或安全状态')
        if not mine_work_safe(state, live, info, client=ex.client):
            if _night_mine_hostile_blocker(state, live, ex.client, 12.0):
                raise EnvBlocked('旧井封口内未确认与近敌隔绝', missing_predicate='diamond_night_hostile_clearance',
                                 searched_volume='下阶前周边 12 格敌情', wake_on='cooldown', retry_after_s=45)
            raise Replan('旧井靠封口下阶不再满足血量、食物或时段条件')

    for target in route[route.index(here) + 1:]:
        stance(here)
        if not _dry_reentry_cells(ex, here, (target,)):
            raise Replan('旧井封口内原阶梯不再干燥可返')
        aim = foot_center(target)
        result = ex.move_to(pos=list(aim), rng=0, timeout=4.0, retries=0, stop_on=('hurt', 'death'))
        yield rec('move_to', result, pos=aim, reason='remembered_sealed_diamond_tread')
        if result.get('interrupted_by') or result.get('dimension_changed'):
            raise Replan('封口后沿旧井移动发生中断') from ApiError('interrupted', extra=result)
        stance(target)
        if not _dry_reentry_cells(ex, here, (target,)):
            raise Replan('旧井封口内到达后未确认原阶梯及回程净空')
        on_landing(target)
        here = target
        if target == route[-1]:
            card_hit('C-1343', f'原 C-1275：保留井口封口，沿原已记矿梯走到钻井端点 Y={target[1]}')


def _solid(block):
    return bare(block.get('name')) in SOLID_SUPPORT and _is_solid_stable(block)


def _cut_envelope(ex, state, cuts, known_air, surface_y, *, cleared=()):
    """Allow only intact rock, connected stair air, and dry cover at the surface lip."""
    boundary = {(x + dx, y + dy, z + dz) for x, y, z in cuts for dx, dy, dz in _FACES}.difference(cuts)
    blocks = mining_blocks(ex, (*cuts, *sorted(boundary)), state=state, force=True)
    floor, roof = _up(cuts[0], -1), _up(cuts[-1])
    if not _solid(blocks.get(floor, {})):
        return None
    for cell in boundary:
        block = blocks.get(cell, {})
        name = bare(block.get('name'))
        if matches_fluid(block):
            return None
        if _solid(block):
            continue
        if cell != roof and cell in known_air and name in _AIR:
            continue
        if cell[1] >= surface_y and (name == 'air' or cuttable_ground_cover(name, block)):
            continue
        return None
    remaining = []
    for cell in cuts:
        block = blocks.get(cell, {})
        name = bare(block.get('name'))
        if matches_fluid(block):
            return None
        if name in _AIR and (cell in cleared or (cell[1] >= surface_y and name == 'air')):
            continue
        if is_protected_cell(cell) or block.get('diggable') is False:
            return None
        if _solid(block) or (cell[1] >= surface_y and cuttable_ground_cover(name, block)):
            remaining.append(name)
        else:
            return None
    return remaining


class _Descent:
    def __init__(self, ex, state, st):
        self.ex, self.state = ex, state
        self.scope, self.epoch = state.world_scope(), ex._preempt_epoch
        self.hp, self.hurt = st.get('health', 20), state.last_hurt_at

    def check(self, st, cell=None):
        if (self.scope != self.state.world_scope() or self.epoch != self.ex._preempt_epoch
                or not _safe(self.state, st) or self.state.last_hurt_at > self.hurt or st.get('health', 20) < self.hp
                or (cell is not None and block_cell(st['pos']) != cell)):
            raise Replan('下井避险期间站位、时段、敌情或会话已变化')
        return st

    def stance(self, cell):
        return self.check(self.state.refresh_status(self.ex.client, max_age_s=0), cell)

    def walk(self, start, target):
        ex, state = self.ex, self.state
        # The lower tread needs all three air cells to step down or jump back up.
        lower, upper = (start, target) if start[1] < target[1] else (target, start)
        if not _dry_reentry_cells(ex, upper, (lower,)):
            raise Replan('已知矿梯不再干燥、承重或保有返程净空')
        self.stance(start)
        dest = foot_center(target)
        try:
            result = ex.move_to(pos=list(dest), rng=0, timeout=4.0, retries=0, stop_on=('hurt', 'death'))
        except Replan as err:
            yield rec('move_to', pos=dest, reason='night_mine_tread', error_code=failure(err)[0])
            raise
        yield rec('move_to', result, pos=dest, reason='night_mine_tread')
        if result.get('interrupted_by') or result.get('dimension_changed'):
            raise Replan('沿矿梯移动被中断') from ApiError('interrupted', extra=result)
        st = state.refresh_status(ex.client, max_age_s=0)
        if st.get('on_ground') is False and st.get('pos') and block_cell(st['pos']) == target:
            st = settle_local_status(ex, state)
        self.check(st, target)
        if not _dry_reentry_cells(ex, upper, (lower,)):
            raise Replan('矿梯抵达后未确认干燥落脚与退路')

    def record(self, route):
        record_mine_trail(self.state, list(map(foot_center, route)), scope=self.scope,
                          dry_descent=True, surface_entry=True)

    def follow(self, route):
        ex, state = self.ex, self.state
        entry = route[0]

        def on_hop(st):
            self.check(st)
            return False

        st = yield from move_segmented(ex, state, entry, rng=0, shore_on_wet=False, reached=on_hop)
        self.check(st, entry)
        for i, (start, target) in enumerate(pairwise(route), start=2):
            yield from self.walk(start, target)
            if target[1] < entry[1]:
                self.record(route[:i])

    def excavate(self, entry):
        ex, state = self.ex, self.state
        apron = camp_refuge_apron_footings(state, dimension=state.world_scope()[0])
        route = [entry]
        known_air = {entry, _up(entry)}
        visited = {(entry[0], entry[2])}
        directions = CARDINALS
        for _ in range(_MAX_DROP):
            origin = x, y, z = route[-1]
            self.stance(origin)
            for dx, dz in directions:
                landing = (x + dx, y - 1, z + dz)
                col = (landing[0], landing[2])
                if col in visited:
                    continue
                cuts = (landing, _up(landing), _up(landing, 2))
                if any(cell in apron for cell in cuts):
                    card_hit('C-1257', '新夜矿梯跳过既有营地门外踏格的开凿方向')
                    continue
                remaining = _cut_envelope(ex, state, cuts, known_air, entry[1])
                if not remaining:
                    continue
                # One pick must pay for the whole step and still be able to remove the plugs.
                allowed = _picks(state, len(remaining) + _NEW_MINE_PLUGS)
                for block in remaining:
                    if required := required_picks_for_ore(block):
                        allowed = allowed.intersection(required)
                if not allowed:
                    continue
                committed = False

                def before_action(st, target):
                    nonlocal committed
                    self.check(st, origin)
                    self.stance(origin)
                    pending = _cut_envelope(ex, state, cuts, known_air, entry[1], cleared=cuts)
                    if pending is None or (target is None and pending):
                        raise MineStepUnsafe('cut', '新矿梯围护、承重或退路已变化')
                    if target is not None and not _picks(state, len(pending) + _NEW_MINE_PLUGS, allowed):
                        raise MineStepUnsafe('budget', '新矿梯保留拆封耐久，停止开凿')
                    self.check(state.st, origin)
                    committed = True

                try:
                    dest, _ = yield from mine_step(ex, state, landing, allowed_picks=allowed,
                                                   plug_caves=False, before_action=before_action, strict=True,
                                                   ground_cover=True, explicit_pick=True)
                except MineStepUnsafe as err:
                    if committed or err.stage != 'cut':
                        raise
                    self.stance(origin)
                    continue
                self.stance(landing)
                if dest is None or not dry_footing(ex, landing, SOLID_SUPPORT):
                    raise Replan('未确认新矿梯安全落脚')
                route.append(landing)
                self.record(route)
                known_air.update(cuts)
                visited.add(col)
                directions = ((dx, dz), *(d for d in CARDINALS if d != (dx, dz)))
                break
            else:
                # C-1554: four strict probes only lacked confirmation; cut one read rock/dirt step.
                landing = yield from lenient_descent_step(
                    ex, state, origin, protected=tuple(apron), visited=tuple(visited),
                    directions=directions, allowed_picks=_picks(state, 3 + _NEW_MINE_PLUGS),
                    guard=lambda status, cell, cuts: self.check(status, origin),
                )
                if landing is None:
                    break
                self.stance(landing)
                if not dry_footing(ex, landing, SOLID_SUPPORT):
                    raise Replan('未确认新矿梯安全落脚')
                route.append(landing)
                self.record(route)
                cuts = (landing, _up(landing), _up(landing, 2))
                known_air.update(cuts)
                visited.add((landing[0], landing[2]))
                card_hit('C-1554', '四向下阶只有未确认读格，挑石/土方向直接开凿')
                dx, dz = landing[0] - x, landing[2] - z
                directions = ((dx, dz), *(d for d in CARDINALS if d != (dx, dz)))
        return route


def _pit_needs_underground_work(state, info):
    """A ground box is worth converting only when the mine goals still need depth."""
    if state.inventory_dirty:
        return False
    from ..loop.diamond_push import diamond_milestone_reached
    from ..loop.goals import PORTAL_OBSIDIAN_COUNT, obsidian_pick_ready

    if not diamond_milestone_reached(state, state.completed_advancements):
        return True
    if obsidian_pick_ready(state) and state.count('obsidian') < PORTAL_OBSIDIAN_COUNT:
        return True
    stations = (info or {}).get('work_stations') or {}
    return bool((state.count('raw_iron') or state.count('iron_ore')) and 'furnace' not in stations)


def surface_pit_mine_ready(state, st, info, *, client=None):
    """C-1522: full-health, stone-pick, cobble-rich ground box may become a mine stair.

    The physical seal, the two-high stair head and hostile isolation are re-proved in
    ``run`` before any cut; ``client=None`` is the state-only selection used by ``blocked``.
    """
    if not info or info.get('kind') != _SURFACE_PIT_KIND or state.inventory_dirty:
        return False
    if (not st.get('pos') or st.get('ready') is not True or st.get('alive') is not True
            or st.get('on_ground') is not True or not info.get('cap') or not info.get('exit_plan')
            or any(info.get(key) for key in ('opening', 'pending_cut', 'building', 'retreat'))):
        return False
    if not shelter_static_allowed(state, st, info) or shelter_hazard(state, st):
        return False
    hp, food = st.get('health'), st.get('food')
    if not (isinstance(hp, (int, float)) and isfinite(hp) and hp >= _SURFACE_PIT_MIN_HP):
        return False
    if not (isinstance(food, (int, float)) and isfinite(food) and food >= DEEP_MINE_NO_FOOD_MINE_FLOOR):
        return False
    if state.get_recent_hurt(max_age_s=5.0) or not state.is_in_sealed_shelter():
        return False
    if state.count('cobblestone') < _SURFACE_PIT_MIN_COBBLE:
        return False
    if not _picks(state, _SURFACE_PIT_PICK_USES + (info.get('exit_pick_uses') or 0), STONE_OR_BETTER_PICKS):
        return False
    if not _pit_needs_underground_work(state, info):
        return False
    if client is None:
        return True
    if hostile_clear(st, 12.0):
        return True
    # The same closed-component evidence C-1510 uses for a sealed mine: a box wall is
    # only trusted after the open component and the head/body sightlines are proved.
    return isolated_night_mine_hostiles(
        client, state, st, radius=12.0, min_dist=0.0, full_blocks=_NIGHT_MINE_FULL_BLOCKS,
    )


def _block_is_solid(block):
    return _solid(block) or bare(block.get('name')) == 'occluded'


def _porch_cells(root, direction):
    """Return the two-high doorway, the stair-head cell, the first tread, its lintel and seals."""
    x, y, z = root
    dx, dz = direction
    px, pz = -dz, dx
    door = (x + dx, y, z + dz)
    head = (x + 2 * dx, y, z + 2 * dz)
    outer = (x + 3 * dx, y, z + 3 * dz)
    landing = (door[0], y - 1, door[2])
    placements = (
        (door[0], y, door[2] - pz), (door[0], y, door[2] + pz),
        (head[0], y, head[2] - pz), (head[0], y, head[2] + pz),
        outer, (head[0], y + 1, head[2]),
    )
    return door, head, landing, (door[0], y + 1, door[2]), placements


def _surface_box_porch_plan(ex, state, root):
    """Pick one box wall that can become a sealed two-high stair without opening the sky."""
    probes = {root}
    for dx, dz in CARDINALS:
        door, head, landing, lintel, placements = _porch_cells(root, (dx, dz))
        probes.update((door, lintel, landing, head, (landing[0], landing[1] - 1, landing[2])))
        probes.update(placements)
        probes.update((cell[0], cell[1] - 1, cell[2]) for cell in placements[:5])
        probes.add((head[0], head[1] - 1, head[2]))
        probes.update((landing[0] + sx, landing[1], landing[2] + sz) for sx, sz in CARDINALS)
    blocks = mining_blocks(ex, tuple(sorted(probes)), state=state, force=True)
    for direction in CARDINALS:
        door, head, landing, lintel, placements = _porch_cells(root, direction)
        support = (landing[0], landing[1] - 1, landing[2])
        sides = ((landing[0] + sx, landing[1], landing[2] + sz) for sx, sz in CARDINALS)
        if (not _block_is_solid(blocks.get(door, {})) or not _block_is_solid(blocks.get(lintel, {}))
                or not _block_is_solid(blocks.get(landing, {})) or not _block_is_solid(blocks.get(support, {}))
                or any(not _block_is_solid(blocks.get(cell, {})) for cell in sides)
                or any(matches_fluid(blocks.get(cell, {})) for cell in (door, lintel, landing, head, support, *sides))):
            continue
        head_block = blocks.get(head, {})
        if not is_open_air_block(head_block) and head_block.get('diggable') is False:
            continue
        if (is_protected_cell(door) or is_protected_cell(landing)
                or blocks.get(door, {}).get('diggable') is False
                or blocks.get(landing, {}).get('diggable') is False):
            continue
        needed = []
        for cell in placements:
            block = blocks.get(cell, {})
            if matches_fluid(block):
                needed = None
                break
            if _block_is_solid(block):
                continue
            if not is_open_air_block(block) and bare(block.get('name')) not in ('air', 'cave_air', 'grass'):
                needed = None
                break
            if is_protected_cell(cell):
                needed = None
                break
            below = (cell[0], cell[1] - 1, cell[2])
            if cell != placements[-1] and not _block_is_solid(blocks.get(below, {})):
                needed = None
                break
            needed.append(cell)
        if needed is not None:
            return direction, needed
    return None


def _open_surface_box_stair(ex, state, info):
    """Cut one two-high doorway and seal its head, then step onto the first stair tread."""
    st = state.refresh_status(ex.client, max_age_s=0)
    root = block_cell(st['pos'])
    plan = _surface_box_porch_plan(ex, state, root)
    if plan is None:
        return False
    direction, placements = plan
    door, head, landing, lintel, seal_cells = _porch_cells(root, direction)
    pick = next((item for item in PICKAXE_ORDER
                 if item in _picks(state, _SURFACE_PIT_PICK_USES + 2, STONE_OR_BETTER_PICKS)), None)
    if pick is None:
        return False
    hp, hurt_at = st.get('health', 0), state.last_hurt_at

    def live():
        now = state.refresh_status(ex.client, max_age_s=0)
        if (now.get('alive') is False or now.get('pos') is None
                or state.last_hurt_at > hurt_at or now.get('health', 0) < hp
                or (state.safety_intent or {}).get('severity') == 'urgent'):
            raise Replan('地面围盒开阶梯期间安全状态已变化')
        return now

    def reseal():
        try:
            here = block_cell(state.st.get('pos') or state.pos)
            if here != root:
                ex.move_to(pos=[root[0] + 0.5, float(root[1]), root[2] + 0.5], rng=0, timeout=3.0,
                           retries=0, stop_on=('death',))
            block = mining_blocks(ex, (door,), state=state, force=True).get(door, {})
            if not _block_is_solid(block) and state.count('cobblestone') > 0:
                ex.place('cobblestone', pos=list(door), stop_on=('death',), retries=0)
        except (Replan, ApiError):
            pass

    try:
        result = ex.dig(list(door), collect=False, tool=pick, stop_on=('hurt', 'death'), retries=0)
        yield rec('dig', result, pos=door, reason='surface_box_stair_door')
        live()
        for cell in placements:
            if state.count('cobblestone') <= 0:
                raise Replan('地面围盒阶梯缺乏封口圆石')
            result = ex.place('cobblestone', pos=list(cell), stop_on=('death',), retries=0)
            yield rec('place', result, pos=cell, reason='surface_box_stair_seal')
        blocks = mining_blocks(ex, (*seal_cells, door, landing, lintel), state=state, force=True)
        if not all(_block_is_solid(blocks.get(cell, {})) for cell in (*seal_cells, lintel)):
            raise Replan('地面围盒阶梯口封口块未确认实心')
        live()
        result = ex.dig(list(landing), collect=False, tool=pick, stop_on=('hurt', 'death'), retries=0)
        yield rec('dig', result, pos=landing, reason='surface_box_stair_tread')
        live()
        dest = foot_center(landing)
        result = ex.move_to(pos=list(dest), rng=0, timeout=4.0, retries=0, stop_on=('hurt', 'death'))
        yield rec('move_to', result, pos=dest, reason='surface_box_stair_first_tread')
        now = live()
        if (result.get('interrupted_by') or result.get('dimension_changed')
                or block_cell(now['pos']) != landing or now.get('on_ground') is not True):
            raise Replan('未确认站上地面围盒开出的第一阶')
    except BaseException:
        reseal()
        raise
    seals = set(info['exit_plan'].get('seal_cells') or ())
    seals.discard(door)
    seals.update(seal_cells)
    seals.add(lintel)
    info['exit_plan'] = {**info['exit_plan'], 'seal_cells': tuple(sorted(seals))}
    info['mine_cells'] = {root: None, landing: root}
    info['work_air'] = tuple(dict.fromkeys((*info.get('work_air', ()), door, landing, head)))
    info['exit_pick_uses'] = (info.get('exit_pick_uses') or 0) + 2
    info['surface_pit_stair'] = True
    info['heading'] = direction
    state.set_sealed_shelter(info)
    card_hit('C-1522', f'地面围盒 {direction} 向开出两格高封闭下阶，转成矿道洞继续夜工')
    return True


def _side_pocket(ex, state, info):
    """C-1522: every stair direction blocked at this tread -> cut a sealed two-high side pocket.

    The pocket stays on the same level, so the return path to the previous tread is unchanged;
    the next stair search starts from a new stance with three fresh diagonal directions.
    """
    st = state.refresh_status(ex.client, max_age_s=0)
    origin = block_cell(st.get('pos') or state.pos)
    x, y, z = origin
    hp, hurt_at = st.get('health', 0), state.last_hurt_at
    pick = next((item for item in PICKAXE_ORDER
                 if item in _picks(state, _SIDE_POCKET_STEPS + (info.get('exit_pick_uses') or 0) + 1,
                                   STONE_OR_BETTER_PICKS)), None)
    if pick is None or state.count('cobblestone') < 1:
        return False
    known = set(info.get('work_air', ()))
    stations = set((info.get('work_stations') or {}).values())
    for direction in CARDINALS:
        dx, dz = direction
        foot, head = (x + dx, y, z + dz), (x + dx, y + 1, z + dz)
        floor, roof = (x + dx, y - 1, z + dz), (x + dx, y + 2, z + dz)
        if any(cell in info['exit_plan'].get('seal_cells', ()) or cell in info.get('mine_cells', ())
               or cell in info.get('exit_cells', ()) or cell in info.get('breach_plugs', ()) or cell in stations
               or is_protected_cell(cell)
               for cell in (foot, head, floor, roof)):
            continue
        blocks = mining_blocks(ex, (foot, head, floor, roof), state=state, force=True)
        if any(matches_fluid(block) for block in blocks.values()):
            continue
        if not all(_block_is_solid(blocks.get(cell, {})) for cell in (foot, head, floor, roof)):
            continue
        if (blocks.get(foot, {}).get('diggable') is False or blocks.get(head, {}).get('diggable') is False
                or _boundary_open(ex, foot, known)[1] or _boundary_open(ex, head, known)[1]):
            continue
        result = ex.dig(list(head), collect=False, tool=pick, stop_on=('hurt', 'death'), retries=0)
        yield rec('dig', result, pos=head, reason='mine_side_pocket_head')
        result = ex.dig(list(foot), collect=False, tool=pick, stop_on=('hurt', 'death'), retries=0)
        yield rec('dig', result, pos=foot, reason='mine_side_pocket_foot')
        dest = foot_center(foot)
        result = ex.move_to(pos=list(dest), rng=0, timeout=4.0, retries=0, stop_on=('hurt', 'death'))
        yield rec('move_to', result, pos=dest, reason='mine_side_pocket_step')
        now = state.refresh_status(ex.client, max_age_s=0)
        if (not now.get('pos') or block_cell(now['pos']) != foot or not now.get('on_ground')
                or result.get('interrupted_by') or result.get('dimension_changed')
                or now.get('health', 0) < hp or state.last_hurt_at > hurt_at):
            raise Replan('侧向分叉后未确认干燥落脚或安全状态')
        info['mine_cells'] = {**info.get('mine_cells', {}), foot: origin}
        info['work_air'] = tuple(dict.fromkeys((*info.get('work_air', ()), foot, head)))
        info['heading'] = direction
        state.set_sealed_shelter(info)
        card_hit('C-1522', f'下阶四向受阻，回退同级侧向开凿封闭分叉 {direction} 并改从新站位下探')
        return True
    return False


@register
class NightMineEntry(Skill):
    name = 'night_mine_entry'
    goal = 'survive:night_mine_entry'
    description = '黄昏沿自家干燥矿梯下井封口，无旧路则开挖短矿梯'
    prepare_home = False
    _diamond_count = None
    _from_shelter = False

    @staticmethod
    def _shelter_source(state, st):
        if (not _safe(state, st) or not is_night_shelter_window(st) or not hostile_clear(st, 12.0)
                or (state.safety_intent or {}).get('kind') in ('heal', 'eat')
                or not state.count('iron_pickaxe') or not state.count('cobblestone') or not _picks(state, 1)):
            return None
        info = shelter_at_stance(state, st)
        if (info is not None and info.get('kind') in ('spawn_shelter', 'surface_box')
                and info.get('exit_plan') and not info.get('pending_cut') and not info.get('hunt_window')
                and shelter_static_allowed(state, st, info)):
            return info

    @classmethod
    def remembered_diamond_entry(cls, state, count, *, from_shelter=False):
        """Planner-only selection: do not substitute an unrelated or newly dug shaft."""
        if from_shelter:
            if cls._shelter_source(state, state.st) is None:
                return None
        elif cls.blocked(state):
            return None
        if not (route := saved_shaft_route(memo_for(state).get_mine_shaft())):
            return None
        if (route[-1][1] >= route[0][1] or dist(state.st['pos'], foot_center(route[0])) > _ENTRY_RADIUS
                or shaft_entry_cooling(state, route[0], dimension='overworld')
                or voxel_cache_for(state).is_unreachable(_DIAMOND_ENTRY_MISS, route[0], dimension='overworld')):
            return None
        entry = cls()
        entry._from_shelter = from_shelter
        entry._diamond_count = count
        return entry

    def _enter_remembered_diamond(self, ex, state, trip, st, *, shelter=None):
        route = saved_shaft_route(memo_for(state).get_mine_shaft())

        def unavailable():
            if route:
                voxel_cache_for(state).mark_unreachable(
                    _DIAMOND_ENTRY_MISS, route[0], dimension='overworld',
                    ttl_s=_NO_SEAL_COOLDOWN_S,
                )
            raise EnvBlocked(
                '旧钻井当前不能保留封口并沿原阶梯下探', missing_predicate='remembered_diamond_seal',
                searched_volume='已记钻井井口与实测下阶封闭面', wake_on='cooldown',
                retry_after_s=_NO_SEAL_COOLDOWN_S,
            )

        if (not route or dist(st['pos'], foot_center(route[0])) > _ENTRY_RADIUS
                or shaft_entry_cooling(state, route[0], dimension='overworld')):
            unavailable()
        prefix = _enclosed_seal_prefix(ex, state, st, route)
        if not prefix:
            unavailable()
        if shelter is not None:
            trip.check(state.refresh_status(ex.client, max_age_s=0))
            yield from NightShelter()._exit_shelter(ex, state, shelter, prepare=False)
            state.set_sealed_shelter(None)
            trip.check(state.refresh_status(ex.client, max_age_s=0))
        interior = tuple(route[len(prefix) - 1:])

        def sealed_interior(root, air, rear, front, sides):
            if root != interior[0]:
                return None
            return _remembered_interior(ex, interior, air, rear, front, sides)

        yield from trip.follow(prefix)
        remember_underground(state, refuge_entry_y=prefix[0][1])
        try:
            yield from seal_mine(ex, state, trip.stance(prefix[-1]),
                                 diamond_shaft=(self._diamond_count, interior, sealed_interior))
        except MineSealUnavailable:
            unavailable()
        if pending_night_diamond(state) == self._diamond_count:
            card_hit('C-1343', '原 C-1275：旧井入口已实测封闭，保留原下阶并恢复采钻')

    @staticmethod
    def _block_reason(state, st):
        if state.world_scope()[0] != 'overworld' or not _safe(state, st) or state.is_in_sealed_shelter():
            return '仅限黄昏或夜间安全站稳的主世界地表'
        cell = block_cell(st['pos'])
        if memo_for(state).is_region_blocked(SURFACE_MINE_ENTRY_DIRECTION, _entry_chunk(cell)):
            return _NO_SAFE_DIRECTION
        if voxel_cache_for(state).is_unreachable(NightMineEntry.name, cell, dimension='overworld'):
            card_hit('C-1191', '拒绝从仍处于冷却的同一站位下井')
            return _UNSAFE_SURFACE
        if voxel_cache_for(state).is_unreachable(_NO_SEAL_KEY, cell, dimension='overworld'):
            return '本站下矿未找到可封闭的干燥矿阶，暂缓重试'
        if confirmed_surface(state) != cell and is_in_known_mine(state, st['pos'], recorded_only=True):
            return '已在已知矿道内，交给原矿道封口或撤离'
        if not state.inventory_dirty and (not state.count('cobblestone') or not _picks(state, 1)):
            return '缺少圆石封口或可拆封的镐'
        return ''

    @classmethod
    def blocked(cls, state):
        st = state.st
        if reason := cls._block_reason(state, st):
            return reason
        if _observed_unsafe_surface(state, block_cell(st['pos'])):
            return _UNSAFE_SURFACE
        return ''

    def can_start(self, state):
        if self._from_shelter:
            return self._shelter_source(state, state.st) is not None
        return super().can_start(state)

    def run(self, ex, state):
        from .home_room_build import build_on_night_entry

        st = state.refresh_status(ex.client, max_age_s=0)
        state.refresh_inventory(ex.client)
        if self._from_shelter:
            if (shelter := self._shelter_source(state, st)) is None:
                raise Replan('不再满足从地面避难所安全转入旧钻井的条件')
            yield from self._enter_remembered_diamond(ex, state, _Descent(ex, state, st), st, shelter=shelter)
            return
        if reason := self._block_reason(state, st):
            if reason == _NO_SAFE_DIRECTION:
                raise _direction_block()
            raise Replan(reason)
        entry = block_cell(st['pos'])
        if not has_open_mine_ceiling(ex, entry) or not dry_footing(ex, entry, SOLID_SUPPORT, allow_cover=True):
            voxel_cache_for(state).mark_unreachable(
                self.name, entry, dimension='overworld', ttl_s=_UNSAFE_SURFACE_COOLDOWN_S,
            )
            card_hit('C-1191', '实测站位不安全，同格下井冷却 30 秒')
            raise Replan(_UNSAFE_SURFACE)
        trip = _Descent(ex, state, st)
        if self._diamond_count is not None:
            yield from self._enter_remembered_diamond(ex, state, trip, st)
            return
        for route in _known_routes(state, st):
            if prefix := _seal_prefix(ex, state, st, route):
                trip.stance(entry)
                yield from trip.follow(prefix)
                remember_underground(state, refuge_entry_y=prefix[0][1])
                if self.prepare_home and (yield from build_on_night_entry(ex, state, prefix, trip)):
                    return
                yield from seal_mine(ex, state, trip.stance(prefix[-1]))
                card_hit('C-986', '黄昏走回自家矿井下井过夜')
                return
        if state.count('cobblestone') < _NEW_MINE_PLUGS:
            raise Replan('新矿道需要两块圆石及可拆封的镐')
        route = yield from trip.excavate(entry)
        st = trip.stance(route[-1])
        if len(route) == 1:
            memo_for(state).record_blocked_region(
                SURFACE_MINE_ENTRY_DIRECTION, _entry_chunk(entry), ttl_s=_ENTRY_CHUNK_COOLDOWN_S,
            )
            card_hit('C-1224', '地表四向开凿和拆封预算检查失败，冷却当前区块 60 秒')
            raise _direction_block()
        short = entry[1] - route[-1][1] < _MAX_DROP
        if not can_seal_mine(state, st) or not _sealable(ex, state, st, route[-1], route[-2]):
            voxel_cache_for(state).mark_unreachable(
                _NO_SEAL_KEY, entry, dimension='overworld', ttl_s=_NO_SEAL_COOLDOWN_S,
            )
            for lower, upper in pairwise(reversed(route)):
                yield from trip.walk(lower, upper)
            raise Replan('新矿梯未确认可封口，沿已验原路返回地表')
        memo = memo_for(state)
        # Do not replace a different primary mine. The new route is still reusable in this life.
        if memo.get_mine_shaft() is None:
            rear, root = route[-2:]
            memo.set_mine_shaft(entry, lowest_pos=root, heading=(root[0] - rear[0], root[2] - rear[2]), route=route)
        remember_underground(state, refuge_entry_y=entry[1])
        if self.prepare_home and (yield from build_on_night_entry(ex, state, route, trip)):
            return
        yield from seal_mine(ex, state, trip.stance(route[-1]))
        if short:
            card_hit('C-1229', '不足八格但已确认干燥可拆封口，留在浅矿继续作业')
            yield rec('night_mine_short_entry', pos=list(route[-1]), depth=entry[1] - route[-1][1])
        card_hit('C-986', '黄昏开凿并逐阶记录干燥新矿梯，封口过夜')


@register
class NightShelterDescent(Skill):
    name = 'night_shelter_descent'
    goal = 'night_shelter_descent'
    description = '从已封口的洞底沿核验干燥的封闭阶梯下探至 Y16'

    @classmethod
    def failure_scope(cls, goal, state):
        if (pos := state.st.get('pos')) and goal == cls.goal:
            return f'{goal}@{state.world_scope()}:{block_cell(pos)}'
        return goal

    @property
    def attempted_scope(self):
        return getattr(self, '_attempted_scope', self.goal)

    @staticmethod
    def _ready(state, st, info, *, client=None):
        from .shelter_work import _shelter_leases, shelter_mining_safety_pause

        if (not info or not st.get('pos') or block_cell(st['pos'])[1] <= SHELTER_DESCENT_Y
                or not info.get('exit_plan') or not info.get('cap') or next(_shelter_leases(state, info), None)):
            return False
        if _descent_pause_remaining(state, info) > 0:
            return False
        if info['kind'] == MINE_SHELTER:
            return bool(info.get('surface_shelter')
                        and mine_work_ready(state, st, info, client=client, branch=True, descent=True))
        if info['kind'] == _SURFACE_PIT_KIND:
            return surface_pit_mine_ready(state, st, info, client=client)
        return (info.get('entrance') is not None and info['kind'] not in (BURY_MODE, 'surface_box', 'spawn_shelter')
                and shelter_static_allowed(state, st, info) and not shelter_mining_safety_pause(state, info)
                and state.count('cobblestone') >= BRANCH_PLUG_RESERVE
                and bool(_picks(state, (info.get('exit_pick_uses') or 0) + 1))
                and mine_work_safe(state, st, info, client=client, descent=True))

    @classmethod
    def blocked(cls, state):
        st = state.st
        return '' if cls._ready(state, st, shelter_at_stance(state, st)) else '没有可安全下探的原地封口洞'

    def run(self, ex, state):
        from .shelter_work import _room, _seal_cells, require_shelter_worksite

        st = state.refresh_status(ex.client, max_age_s=0)
        state.refresh_inventory(ex.client)
        info = shelter_at_stance(state, st)
        if not self._ready(state, st, info, client=ex.client):
            raise Replan('下探前未确认封口、耐久、补给或安全站位')
        self._attempted_scope = self.failure_scope(self.goal, state)
        original = None
        if info['kind'] != MINE_SHELTER:
            # Verify the physical seal here; the dedicated descent gate is reapplied below.
            st, original = require_shelter_worksite(ex, state)
            if not self._ready(state, st, original, client=ex.client):
                raise Replan('封口洞下探前站位已变化')
            root = block_cell(st['pos'])
            seals = tuple(cell for cell in _seal_cells(original) if cell not in original.get('bed_recess_air', ()))
            air, reserved = _room(original)
            info = {
                'kind': MINE_SHELTER, 'dim': original['dim'], 'pos': root, 'scope': state.world_scope(),
                'cap': original['cap'], 'surface_shelter': original,
                'exit_plan': {'seal_cells': seals + tuple(original.get('bed_recess_shell', ()))},
                'exit_cells': original.get('exit_cells', ()), 'exit_pick_uses': original.get('exit_pick_uses') or 0,
                'entered_at': original.get('entered_at'), 'mine_cells': {root: None}, 'work_air': tuple(air),
                'breach_plugs': (), 'heading': CARDINALS[0],
                'stair_reserved': frozenset(reserved | {_up(root, -1)}),
                'work_stations': original.get('work_stations', {}),
            }
            original_air = info['work_air']
            if original.get('kind') == _SURFACE_PIT_KIND:
                try:
                    opened = yield from _open_surface_box_stair(ex, state, info)
                except Replan as err:
                    raise EnvBlocked(
                        str(err), missing_predicate='surface_box_stair', searched_volume=_SURFACE_PIT_SEARCHED,
                        wake_on='cooldown', retry_after_s=_SURFACE_PIT_RETRY_S,
                    ) from err
                if not opened:
                    raise EnvBlocked(
                        '地面围盒四向均未找到可两格高封闭的下阶口', missing_predicate='surface_box_stair',
                        searched_volume=_SURFACE_PIT_SEARCHED, wake_on='cooldown',
                        retry_after_s=_SURFACE_PIT_RETRY_S,
                    )
            state.set_sealed_shelter(info)
        paused = None
        try:
            progressed = yield from mine_enclosed_branch(
                ex, state, info, ores=SHORT_IRON_ORES, picks=STONE_OR_BETTER_PICKS,
                deadline=monotonic() + 90.0, descent_only=True, lenient_descent=True,
            )
        except EnvBlocked:
            raise
        except Replan as err:
            paused = err
        finally:
            if (original is not None and state.world_scope() == info['scope'] and state.st.get('pos')
                    and block_cell(state.pos) == info['pos'] and len(info['mine_cells']) == 1
                    and info['work_air'] == original_air
                    and not any(info.get(key) for key in ('pending_cut', 'breach_plugs', 'opening', 'retreat'))
                    and not (state.get_sealed_shelter() or {}).get('opening')):
                state.set_sealed_shelter(original)
        if paused is not None:
            st = state.st
            sealed = shelter_at_stance(state, st)
            if (state.world_scope() == info['scope'] and sealed is not None and sealed.get('cap')
                    # An in-flight cut must stay retried so the seam is repaired, not slept on.
                    and not any(sealed.get(key) for key in (
                        'opening', 'building', 'retreat', 'refuge_only', 'pending_cut'))
                    and (state.safety_intent or {}).get('severity') != 'urgent'
                    and not state.get_recent_hurt(max_age_s=4.0)):
                _pause_descent(state, info)
                card_hit('C-1411', f'封口下探被本地作业条件暂停，整个封口洞冷却 {_DESCENT_PAUSE_COOLDOWN_S:g} 秒')
                raise EnvBlocked(
                    str(paused), missing_predicate='safe_descent_work',
                    searched_volume=_DESCENT_PAUSE_SEARCHED, wake_on='cooldown',
                    retry_after_s=_DESCENT_PAUSE_COOLDOWN_S,
                ) from paused
            raise paused
        if not progressed:
            if (yield from _side_pocket(ex, state, info)):
                progressed = yield from mine_enclosed_branch(
                    ex, state, info, ores=SHORT_IRON_ORES, picks=STONE_OR_BETTER_PICKS,
                    deadline=monotonic() + 90.0, descent_only=True, lenient_descent=True,
                )
        if not progressed:
            card_hit('C-1522', '四向与侧向分叉均未找到下阶，20 秒后复核而不是原地干等 60 秒')
            raise EnvBlocked('洞底四向未找到可安全下探的封闭阶梯', missing_predicate=self.name,
                             searched_volume='当前脚格的四向下阶与同级侧向分叉', wake_on='cooldown',
                             retry_after_s=_SURFACE_PIT_RETRY_S)
