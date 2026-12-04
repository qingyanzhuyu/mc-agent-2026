"""Find and excavate a dry, single-entrance room off a recorded mine stair."""

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Skill
from .camp_plan import is_protected_cell
from .field import place_block
from .home_room import (
    FIXTURES, PLUG, HomeRoom, _guard, active_home, check_home_work, dig_home_cell,
    ensure_home_fixture, home_approach, open_home, pending_home_open, walk_home_cell,
)
from .items import AIR, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, bare, best_pickaxe
from .mining import CARDINALS, SOLID_SUPPORT, dry_footing
from .mining_terrain import mining_blocks
from .mine_shaft import saved_shaft_route
from .mine_shelter import _picks
from .night_shelter import _can_dig_cell, _is_solid_stable
from .ore_ledger import required_picks_for_ore
from .registry import register
from .sightline import STATION_EYE_REACH, block_cell, can_reach_block
from .world_memo import memo_for

_OPEN = AIR - {'void_air'}
_FACES = ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0))


def _solid(block):
    return bare(block.get('name')) in SOLID_SUPPORT and _is_solid_stable(block)


def _geometry(room):
    columns = ((0, 0), *((depth, side) for depth in range(1, 4) for side in (0, -1, 1)))
    inside = {room.cell(depth, side, dy) for depth, side in columns for dy in (0, 1)}
    shell = {(x + dx, y + dy, z + dz) for x, y, z in inside for dx, dy, dz in _FACES} - inside
    approach = {room.cell(-1, dy=y) for y in (0, 1)}
    floor = {room.cell(depth, side, -1) for depth, side in columns}
    shell -= approach | floor
    return columns, inside, shell, floor, approach


def home_enclosure_intact(ex, state, room):
    _, _, shell, floor, _ = _geometry(room)
    blocks = mining_blocks(ex, shell | floor, state=state, force=True)
    return all(_solid(blocks.get(cell, {})) for cell in shell | floor)


def _envelope(ex, state, room):
    columns, inside, shell, floor, approach = _geometry(room)
    under = {(x, y - 1, z) for x, y, z in floor}
    blocks = mining_blocks(ex, sorted(inside | shell | floor | under | approach), state=state, force=True)
    if any(not _solid(blocks.get(cell, {})) for cell in shell):
        return None
    if any(bare(blocks.get(cell, {}).get('name')) not in _OPEN for cell in approach):
        return None
    missing_floor = set()
    for x, y, z in floor:
        cell = x, y, z
        block = blocks.get(cell, {})
        if _solid(block):
            continue
        if bare(block.get('name')) not in _OPEN or not _solid(blocks.get((x, y - 1, z), {})):
            return None
        missing_floor.add(cell)
    allowed = STONE_OR_BETTER_PICKS
    cuts = 0
    for cell in inside:
        block = blocks.get(cell, {})
        name = bare(block.get('name'))
        if name in _OPEN:
            continue
        if not _solid(block) or is_protected_cell(cell) or not _can_dig_cell(block, has_pick=True)[0]:
            return None
        cuts += 1
        if required := required_picks_for_ore(name):
            allowed = allowed.intersection(required)
    usable = _picks(state, cuts + 3, allowed)
    pick = next((tool for tool in reversed(PICKAXE_ORDER) if tool in usable), None)
    return (columns, blocks, missing_floor, pick) if pick is not None else None


def excavate_home(ex, state, room, *, plan=None):
    check = _guard(ex, state)
    if block_cell(check()['pos']) != room.anchor or not dry_footing(ex, room.anchor, SOLID_SUPPORT):
        raise Replan('据点开凿须从已核实的矿梯侧壁开始')
    state.refresh_inventory(ex.client)
    if plan is None:
        plan = _envelope(ex, state, room)
    if plan is None:
        raise Replan('未确认据点的干燥封闭围护、实底和可开凿空间')
    columns, blocks, holes, pick = plan
    _, _, shell, _, _ = _geometry(room)
    if state.count(PLUG) < len(holes):
        raise Replan('据点地板不平，缺少用于填实底的圆石')
    for depth, side in columns:
        # Open the head first. At each newly opened column its roof is intact.
        for dy in (1, 0):
            cell = room.cell(depth, side, dy)
            if bare(blocks[cell].get('name')) not in _OPEN:
                exposed = {(cell[0] + dx, cell[1] + dy, cell[2] + dz)
                           for dx, dy, dz in _FACES} & shell
                fresh = mining_blocks(ex, (cell, *exposed), state=state, force=True)
                if (bare(fresh.get(cell, {}).get('name')) != bare(blocks[cell].get('name'))
                        or not _can_dig_cell(fresh.get(cell, {}), has_pick=True)[0]
                        or any(not _solid(fresh.get(side, {})) for side in exposed)):
                    raise Replan('开凿前围护或目标方块已变化')
                yield from dig_home_cell(ex, state, cell, check, tool=pick)
        floor = room.cell(depth, side, -1)
        if floor in holes:
            def check_floor(st):
                if not can_reach_block(ex, check(st), floor, reach=STATION_EYE_REACH):
                    raise Replan('据点地板缺口不可安全触达')

            yield from place_block(ex, state, PLUG, floor, check_status=check_floor)
            card_hit('C-1241', '先垫平室内据点地板缺口，再走入或摆设备')
        if side == 0:
            yield from walk_home_cell(ex, state, room.cell(depth), check)
    if _envelope(ex, state, room) is None or any(
            not dry_footing(ex, room.cell(depth, side), SOLID_SUPPORT) for depth, side in columns):
        raise Replan('据点完工后未确认两格净空、承重与四壁封闭')
    memo_for(state).set_home_room(room.entry, room.door, room.forward, route=room.route)
    card_hit('C-1241', '在矿井侧壁挖成3×3×2室内据点，登记入口和固定站位')
    yield from walk_home_cell(ex, state, room.stand, check)


def _build_route(state):
    from .mine_return import recorded_dry_surface_entry
    from .surface_return import confirmed_surface

    route = saved_shaft_route(memo_for(state).get_mine_shaft())
    if route and (confirmed_surface(state) == route[0] or recorded_dry_surface_entry(state, route[0])):
        return route[:13]
    return []


def furnish_shaft_room(ex, state, route, *, anchor_only=False):
    """Build from a verified stair, or leave the existing mine shelter path in charge."""
    check = _guard(ex, state)
    entry = route[0]
    for i, anchor in enumerate(route[1:], 1):
        if not 3 <= entry[1] - anchor[1] <= 12 or (anchor_only and i != len(route) - 1):
            continue
        yield from home_approach(ex, state, entry, anchor, check, prefix=route)
        state.refresh_inventory(ex.client)
        for dx, dz in CARDINALS:
            room = HomeRoom(entry, (anchor[0] + dx, anchor[1], anchor[2] + dz), (dx, dz), tuple(route[:i + 1]))
            if (plan := _envelope(ex, state, room)) is None or len(plan[2]) > state.count(PLUG):
                continue
            yield from excavate_home(ex, state, room, plan=plan)
            for kind in FIXTURES:
                yield from ensure_home_fixture(ex, state, room, kind)
            return room
    return None


def build_on_night_entry(ex, state, route, trip):
    from .home_room import seal_home
    from .home_room_bed import home_bed_ready

    if active_home(state) is not None or best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
        return False
    room = yield from furnish_shaft_room(ex, state, route, anchor_only=True)
    if room is None:
        return False
    state.refresh_inventory(ex.client)
    if home_bed_ready(state, room) and state.count(PLUG) >= 2:
        yield from seal_home(ex, state, room)
        return True
    check = _guard(ex, state)
    yield from walk_home_cell(ex, state, room.door, check)
    yield from walk_home_cell(ex, state, room.anchor, check)
    trip.stance(room.anchor)
    return False


@register
class BuildHomeRoom(Skill):
    name = 'build_home_room'
    description = '在自己的干燥矿井侧壁开凿室内据点并配置工作站'
    goal = 'survive:home_room'
    cooldown_s = 90.0

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        if state.in_safe_mode or state.inventory_dirty or state.is_in_sealed_shelter():
            return '先完成保命或同步背包'
        try:
            check_home_work(state, st)
        except Replan as exc:
            return str(exc)
        room = active_home(state, st)
        if room is not None:
            if room.contains(st['pos']) and pending_home_open(state, room):
                return ''
            return '200格内已有室内据点'
        if best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
            return '缺石镐或更好的镐'
        route = _build_route(state)
        if not route or block_cell(st['pos']) not in route or not any(
            3 <= route[0][1] - cell[1] <= 12 for cell in route
        ):
            return '等待首次踏上已记录的近场干燥矿梯'
        return ''

    def run(self, ex, state):
        from .mine_return import has_open_mine_ceiling

        check = _guard(ex, state)
        st = check()
        if room := active_home(state, st):
            yield from open_home(ex, state, room, check)
            return
        route = _build_route(state)
        if not route or not has_open_mine_ceiling(ex, route[0]):
            raise Replan('未确认可用的地表井口与矿梯')
        if (yield from furnish_shaft_room(ex, state, route)) is not None:
            return
        raise EnvBlocked('矿梯侧壁未观察到可安全围合的据点', missing_predicate='dry_home_room',
                         searched_volume='井口以下3–12格、每级四面侧壁', wake_on='cooldown', retry_after_s=90.0)
