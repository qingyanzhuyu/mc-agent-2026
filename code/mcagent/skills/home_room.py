"""Persistent Overworld room: one entrance and reserved fixture cells off the stairs."""
from dataclasses import dataclass, field
from itertools import pairwise
from math import dist, hypot
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import rec
from .field import place_block, settle_local_status
from .items import AIR, bare
from .mining import SOLID_SUPPORT, dry_footing
from .nav import NavRouteBlocked, move_segmented
from .night_shelter import night_work_safety, shelter_at_stance, shelter_hazard
from .observations import observe_block
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, foot_center
from .voxel_cache import track_local_mutation
from .world_memo import memo_for

Cell = tuple[int, int, int]
STOP = ('hurt', 'death')
PLUG = 'cobblestone'
ROOM_RADIUS = 200
FIXTURES = ('crafting_table', 'furnace', 'chest')
_OPEN = AIR - {'void_air'}
_SEALED = WeakKeyDictionary()
_HOME_APPROACH_COOLDOWN_S = 300.0
_HOME_APPROACH_CATEGORY = 'home_approach'
_HOME_APPROACH_BLOCKED = 'home_route_blocked'


@dataclass(frozen=True)
class HomeRoom:
    entry: Cell
    door: Cell
    forward: tuple[int, int]
    route: tuple[Cell, ...] = field(default=(), compare=False)

    def cell(self, depth, side=0, dy=0):
        x, y, z = self.door
        dx, dz = self.forward
        return x + depth * dx - side * dz, y + dy, z + depth * dz + side * dx

    @property
    def anchor(self): return self.cell(-1)

    @property
    def stand(self): return self.cell(1)

    @property
    def bed_foot(self): return self.cell(2)

    @property
    def bed_head(self): return self.cell(3)

    @property
    def crafting_table(self): return self.cell(1, -1)

    @property
    def furnace(self): return self.cell(1, 1)

    @property
    def chest(self): return self.cell(2, -1)

    def contains(self, pos):
        if pos is None:
            return False
        x, y, z = block_cell(pos)
        dx, dz = self.forward
        x, z = x - self.door[0], z - self.door[2]
        return y == self.door[1] and 1 <= x * dx + z * dz <= 3 and abs(z * dx - x * dz) <= 1


def active_home(state, status=None):
    """Return the remembered home within its horizontal catchment, not proof of being inside."""
    from .mine_shaft import shaft_entry_cooling

    st = state.snapshot() if status is None else status
    if bare(st.get('dimension')) != 'overworld' or st.get('pos') is None:
        return None
    memo = memo_for(state)
    raw = memo.get_home_room()
    if raw is None:
        return None
    entry = tuple(raw['entry'])
    if hypot(st['pos'][0] - entry[0], st['pos'][2] - entry[2]) > ROOM_RADIUS:
        return None
    if shaft_entry_cooling(state, entry, dimension='overworld'):
        card_hit('C-1335', '井口仍在矿井退避期，跳过室内据点')
        return None
    if memo.is_blocked(entry, category=_HOME_APPROACH_CATEGORY, error_code=_HOME_APPROACH_BLOCKED):
        card_hit('C-1335', '返家线路仍在退避期，改用非据点路径')
        return None
    return HomeRoom(entry, tuple(raw['door']), tuple(raw['forward']), tuple(map(tuple, raw.get('route', ()))))


class HomeWorkUnavailable(Replan):
    """An optional indoor job failed a local check, not an action interruption."""


def check_home_work(state, st):
    prefix = '室内据点作业须确认主世界干燥安全站位'
    if bare(st.get('dimension')) != 'overworld' or st.get('dimension_changing'):
        raise Replan(f'{prefix}：dimension')
    if st.get('ready') is not True or st.get('alive') is not True:
        raise Replan(f'{prefix}：{"not_ready" if st.get("ready") is not True else "not_alive"}')
    if (state.safety_intent or {}).get('severity') == 'urgent':
        raise Replan(f'{prefix}：urgent_safety_intent')
    for reason, blocked in (
        ('missing_position', not st.get('pos')),
        ('not_on_ground', st.get('on_ground') is not True),
        ('is_sleeping', st.get('is_sleeping')),
    ):
        if blocked:
            raise HomeWorkUnavailable(f'{prefix}：{reason}')
    reason, waived = night_work_safety(state, st, clear_dist=8.5, min_hp=14.0)
    if reason:
        if reason in ('recent_hurt', 'safe_mode'):
            raise Replan(f'{prefix}：night_work_safety={reason}')
        raise HomeWorkUnavailable(f'{prefix}：night_work_safety={reason}')
    if shelter_hazard(state, st):
        raise Replan(f'{prefix}：shelter_hazard')
    if waived:
        card_hit('C-588', '已知覆盖站位的夜间作业放行高差至少四格的近敌')
    return st


def _guard(ex, state):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hp, hurt_at = state.hp, state.last_hurt_at

    def check(st=None):
        if st is None:
            st = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan('室内据点作业被抢占或会话已变化')
        if state.hp < hp or state.last_hurt_at > hurt_at:
            raise Replan('室内据点作业中断：hurt')
        return check_home_work(state, st)

    return check


def _check_home_receipt(receipt):
    if receipt.get('dimension_changed'):
        raise Replan('室内据点作业中断：dimension_changed') from ApiError('dimension_changed', extra=receipt)
    if cause := receipt.get('interrupted_by') or ('stop' if receipt.get('stop_reason') == 'interrupted' else None):
        raise Replan(f'室内据点作业中断：{cause}') from ApiError('interrupted', str(cause), {'cause': cause})


def walk_home_cell(ex, state, cell, check, *, stair=False):
    from .mine_return import _dry_reentry_cells

    st = check()
    here = block_cell(st['pos'])
    if here == cell:
        return st
    if stair:
        upper, lower = (here, cell) if here[1] >= cell[1] else (cell, here)
        if not _dry_reentry_cells(ex, upper, (lower,)):
            raise HomeWorkUnavailable('据点矿梯实底或返程净空已变化')
    elif not dry_footing(ex, cell, SOLID_SUPPORT):
        raise HomeWorkUnavailable('据点踏格实底或净空未确认')
    result = ex.move_to(pos=list(foot_center(cell)), rng=0, timeout=4, retries=0, stop_on=STOP)
    yield rec('move_to', result, pos=cell, reason='home_room')
    _check_home_receipt(result)
    st = settle_local_status(ex, state)
    check(st)
    if block_cell(st['pos']) != cell or not dry_footing(ex, cell, SOLID_SUPPORT, allow_cover=stair):
        raise Replan('未抵达已确认的据点踏格')
    return st


def dig_home_cell(ex, state, cell, check, *, tool):
    if not can_reach_block(ex, check(), cell, reach=DIG_EYE_REACH):
        raise Replan('据点开凿格没有安全挖掘视线')
    with track_local_mutation(ex, state, cell, dimension='overworld'):
        result = ex.dig(list(cell), tool=tool, collect=False, retries=0, stop_on=STOP)
    yield rec('dig', result, pos=cell, reason='home_room')
    _check_home_receipt(result)
    check()
    if bare(observe_block(ex, cell, force=True).get('name')) not in _OPEN:
        raise Replan('据点开凿格未确认腾空')


def open_home(ex, state, room, check=None):
    from .mine_shelter import mine_plug_pick

    check = check or _guard(ex, state)
    if not (room.contains(check()['pos']) or block_cell(state.pos) == room.anchor):
        raise Replan('只从已验证的据点内侧或矿梯拆封')
    cells = (room.cell(0, dy=1), room.door)
    names = tuple(bare(observe_block(ex, cell, force=True).get('name')) for cell in cells)
    if any(name not in _OPEN and name != PLUG for name in names):
        raise Replan('据点入口被未知方块占用，不拆除')
    if plugs := names.count(PLUG):
        state.refresh_inventory(ex.client)
        # A bed respawn can leave the player inside with an empty inventory.
        tool = mine_plug_pick(state, plugs) or 'hand'
        for cell, name in zip(cells, names):
            if name == PLUG:
                yield from dig_home_cell(ex, state, cell, check, tool=tool)
                card_hit('C-1241', '从安全侧拆掉室内据点封门块')
    _SEALED.pop(state, None)


def pending_home_open(state, room, *, read_block=None):
    key = state.world_scope(), room.door
    if _SEALED.get(state) == key:
        return True
    if read_block is not None and any(
        bare((read_block(cell) or {}).get('name')) == PLUG for cell in (room.door, room.cell(0, dy=1))
    ):
        # The physical plug survives process restarts and respawns.
        _SEALED[state] = key
        return True
    return False


def sealed_home_at_stance(ex, state, room, st):
    return room is not None and room.contains(st.get('pos')) and pending_home_open(
        state, room, read_block=lambda cell: observe_block(ex, cell, force=True),
    )


def allow_home_work_fallback(ex, state, room, exc):
    st = state.snapshot()
    scope, epoch = state.world_scope(), ex._preempt_epoch
    if (state.is_in_sealed_shelter() or shelter_at_stance(state, st) is not None
            or sealed_home_at_stance(ex, state, room, st)):
        raise exc
    if state.world_scope() != scope or ex._preempt_epoch != epoch or (state.safety_intent or {}).get('severity') == 'urgent':
        raise Replan('室内据点切换现场作业期间被抢占或会话已变化') from exc
    card_hit('C-1337', f'放弃可选室内作业，交给原有现场检查：{exc}')


def seal_home(ex, state, room):
    from .home_room_build import home_enclosure_intact
    from .mine_shelter import mine_plug_pick

    check = _guard(ex, state)
    if not room.contains(check()['pos']):
        raise Replan('只从据点室内封门')
    if not home_enclosure_intact(ex, state, room):
        raise Replan('室内据点围护或地板受损，不能封门睡眠')
    cells = (room.door, room.cell(0, dy=1))
    names = tuple(bare(observe_block(ex, cell, force=True).get('name')) for cell in cells)
    if any(name not in _OPEN and name != PLUG for name in names):
        raise Replan('据点入口被未知方块占用，不封闭')
    state.refresh_inventory(ex.client)
    if state.count(PLUG) < sum(name in _OPEN for name in names):
        raise Replan('室内据点缺圆石封门')
    if not mine_plug_pick(state, len(cells) + 1):
        raise Replan('室内据点缺少够拆封并继续作业的镐')
    for cell, name in zip(cells, names):
        if name != PLUG:
            def check_site(st):
                if not room.contains(check(st)['pos']) or not can_reach_block(
                    ex, st, cell, reach=STATION_EYE_REACH,
                ):
                    raise Replan('室内封门前未确认站位和视线')

            def confirmed(_pos, _block):
                _SEALED[state] = state.world_scope(), room.door

            yield from place_block(ex, state, PLUG, cell, check_status=check_site, on_confirmed=confirmed)
    _SEALED[state] = state.world_scope(), room.door
    card_hit('C-1241', '据点两格入口已封严，留在室内入睡')


def home_approach(ex, state, entry, anchor, check, *, prefix=()):
    from .mine_return import is_in_known_mine, return_to_surface_from_mine
    from .mine_shaft import saved_shaft_route

    st = check()
    here = block_cell(st['pos'])
    if here == anchor:
        return
    memo = memo_for(state)
    shaft = memo.get_mine_shaft()
    route = saved_shaft_route(shaft) if shaft and block_cell(shaft['entry']) == entry else []
    if anchor not in route:
        route = list(prefix)
    if anchor not in route:
        raise Replan('未保存通往室内据点的矿梯')
    end = route.index(anchor)
    if here not in route:
        if is_in_known_mine(state, st['pos'], require_record=True):
            yield from return_to_surface_from_mine(ex, state)
            st = check()
            here = block_cell(st['pos'])
        if here not in route:
            scope, epoch = state.world_scope(), ex._preempt_epoch
            entry_pos = foot_center(entry)
            entry_checked = dist(st['pos'], entry_pos) <= 24

            def check_entry():
                if not dry_footing(ex, entry, SOLID_SUPPORT, force=True, allow_cover=True):
                    raise NavRouteBlocked('返家前未确认井口落脚', waypoint=entry_pos)

            def on_hop(st):
                nonlocal entry_checked
                check(st)
                # Verify the loaded entrance before the exact hop can target it.
                if not entry_checked and dist(st['pos'], entry_pos) <= 16:
                    card_hit('C-1290', '远距返家分段接近后，才鲜读井口实底与净空')
                    check_entry()
                    entry_checked = True
                return False

            try:
                if entry_checked:
                    check_entry()
                yield from move_segmented(ex, state, entry_pos, rng=0, max_hops=18,
                                          shore_on_wet=False, reached=on_hop)
            except NavRouteBlocked:
                # Plain Replan from safety/session guards is not evidence of a blocked route.
                if (state.world_scope() == scope and ex._preempt_epoch == epoch
                        and not shelter_hazard(state, state.snapshot())):
                    memo.mark_unreachable(entry, dimension=scope[0], category=_HOME_APPROACH_CATEGORY,
                                          error_code=_HOME_APPROACH_BLOCKED, cooldown_s=_HOME_APPROACH_COOLDOWN_S)
                    card_hit('C-1335', '返家分段线路受阻，按井口记录300秒退避')
                raise
            here = block_cell(check()['pos'])
    if here not in route:
        raise Replan('返家未抵达旧矿梯')
    start = route.index(here)
    path = route[start:end + 1] if start <= end else list(reversed(route[end:start + 1]))
    for _, cell in pairwise(path):
        yield from walk_home_cell(ex, state, cell, check, stair=True)


def enter_home(ex, state, room):
    check = _guard(ex, state)
    st = state.refresh_status(ex.client, max_age_s=0)
    if (st.get('on_ground') is not True and bare(st.get('dimension')) == 'overworld'
            and st.get('ready') is True and st.get('alive') is True and st.get('pos')
            and not shelter_hazard(state, st)):
        card_hit('C-1320', '返家前干地滞空，短轮询等待落地')
        st = settle_local_status(ex, state)
    st = check(st)
    if room.contains(st['pos']):
        if block_cell(st['pos']) == room.stand:
            return st
        return (yield from walk_home_cell(ex, state, room.stand, check))
    if state.is_in_sealed_shelter():
        raise Replan('不穿越当前封口避难所返家')
    yield from home_approach(ex, state, room.entry, room.anchor, check, prefix=room.route)
    yield from open_home(ex, state, room, check)
    yield from walk_home_cell(ex, state, room.door, check)
    st = yield from walk_home_cell(ex, state, room.stand, check)
    card_hit('C-1241', '沿已记录的井口和入口回到室内据点')
    return st


def ensure_home_fixture(ex, state, room, kind, *, existing_only=False, reserve_planks=0):
    from .camp_plan import PLANK_ITEMS
    from .mine_return import _make_local_planks, _plank_stock
    from .recipes import craft_recipe, has_craft_materials

    if kind not in FIXTURES:
        raise ValueError(kind)
    cell = getattr(room, kind)
    check = _guard(ex, state)
    st = yield from enter_home(ex, state, room)
    name = bare(observe_block(ex, cell, force=True).get('name'))
    if name != kind:
        if existing_only:
            return None
        if name not in _OPEN:
            raise HomeWorkUnavailable('室内工作站预留格已被占用，不另找临时摆放点')
        state.refresh_inventory(ex.client)
        if not state.count(kind):
            wood = 4 if kind == 'crafting_table' else 8 if kind == 'chest' else 0
            if wood:
                if _plank_stock(state, include_inputs=True) < wood + reserve_planks:
                    return None
                yield from _make_local_planks(ex, state, wood + reserve_planks)
                if max(state.count(item) for item in PLANK_ITEMS) < wood:
                    return None
            elif not has_craft_materials(kind, {'cobblestone': state.count('cobblestone'),
                                                'cobbled_deepslate': state.count('cobbled_deepslate'),
                                                'blackstone': state.count('blackstone')}):
                return None
            table = None
            if kind != 'crafting_table':
                table = yield from ensure_home_fixture(ex, state, room, 'crafting_table', reserve_planks=wood)
                if table is None:
                    return None
            yield from craft_recipe(ex, state, kind, table_pos=table, check_request=check)

        def check_site(stance):
            if (block_cell(check(stance)['pos']) != room.stand
                    or not dry_footing(ex, cell, SOLID_SUPPORT)
                    or not can_reach_block(ex, stance, cell, reach=STATION_EYE_REACH)):
                raise HomeWorkUnavailable('室内预留工作站落点失去干燥实底、净空或视线')

        yield from place_block(ex, state, kind, cell, check_status=check_site)
    if not can_reach_block(ex, check(st if name == kind else None), cell, reach=STATION_EYE_REACH):
        raise HomeWorkUnavailable('室内预留工作站失去交互视线')
    memo_for(state).set_camp(room.entry, **{kind: cell}, chest_role='kit' if kind == 'chest' else None)
    card_hit('C-1241', f'使用室内据点固定{kind}格，不寻找野外落点')
    return cell
