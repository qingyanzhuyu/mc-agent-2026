"""Work a single verified mine stance, without starting a route or opening its seals."""
from time import monotonic, sleep

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .camp_plan import empty_slot_count, full_without_pickup_stack, is_protected_cell
from .field import _has_silk_touch
from .interaction import use_item_on
from .iron_lava import _lava_source
from .items import OPEN_AIR, bare, is_open_air_block, stack_remaining_durability
from .mine_shelter import (
    _faces, _picks, _read, _up, check_mine_seals, mine_shelter_at_stance,
    mine_work_safe, mine_work_scope,
)
from .mining import prepare_mining_pick
from .nav import overlaps_player_aabb
from .night_shelter import _bury_full
from .observations import observe_block
from .registry import register
from .sightline import (
    STATION_EYE_REACH, block_cell, can_reach_block, eye_pos, eye_to_block_dist, ray_clear_to_point,
)
from .voxel_cache import track_local_mutation, voxel_cache_for
from .world_memo import memo_for

_ITEMS = ('lava_bucket', 'obsidian', 'flint')
_OBSIDIAN_PICKS = frozenset({'diamond_pickaxe', 'netherite_pickaxe'})
_STOP = ('hurt', 'death')
_GRAVEL_TRIES = 8
_OPTIONAL_RETRY_S = 120.0
_OPTIONAL_ITEMS = frozenset(('flint', 'lava_bucket'))
_RECESS_ROCK = frozenset({'stone', 'deepslate', 'cobblestone', 'cobbled_deepslate',
                          'andesite', 'diorite', 'granite', 'tuff', 'calcite'})
_SEARCHED_VOLUME = '与当前封闭矿段净空相邻、原地眼距 3.5 格内的材料面或安全凹槽'


def _ready(state, st, info, item=None, *, client=None):
    # Exhausting a fishbone branch says nothing about work at the current stance.
    reserve = info['exit_pick_uses']
    if not (info['exit_plan']['seal_cells'] and mine_work_safe(state, st, info, client=client)
            and state.count('cobblestone') and _picks(state, reserve)):
        return False
    if item in ('lava_bucket', 'obsidian') and st.get('health', 0) < 12:
        return False
    if item == 'obsidian':
        return bool(_picks(state, reserve + 1, _OBSIDIAN_PICKS)) and not full_without_pickup_stack(state, ('obsidian',))
    if item == 'flint':
        return not full_without_pickup_stack(state, ('flint',))
    if item == 'lava_bucket':
        buckets = state.count('bucket')
        return buckets > 0 and (buckets == 1 or empty_slot_count(state) != 0)
    return True


def _protected(info):
    route = (*info['mine_cells'], *info['exit_cells'])
    return (set(info['exit_plan']['seal_cells']) | set(info['breach_plugs']) | set(info.get('stair_reserved', ()))
            | {p for cell in route for p in (_up(cell, -1), cell, _up(cell))})


def _frontier(st, air, protected, *, pickup):
    """Only faces touching recorded interior; item pickup never paths to a drop."""
    here = block_cell(st['pos'])
    cells = {
        cell for p in air for cell in _faces(p)
        if cell not in protected and eye_to_block_dist(st, cell) <= STATION_EYE_REACH
        and (not pickup or (here[1] <= cell[1] <= here[1] + 1
                             and abs(here[0] - cell[0]) + abs(here[2] - cell[2]) == 1))
    }
    return sorted(cells, key=lambda cell: (eye_to_block_dist(st, cell), cell))


def _has_hint(state, st, info, item):
    if monotonic() < info.get('material_retry_at', {}).get(item, 0.0):
        return False
    if item == 'lava_bucket' or (item == 'flint' and state.count('gravel')):
        return True  # A bucket needs no prior lava memo in this verified chamber.
    cache = voxel_cache_for(state)
    dim = info['dim']
    cells = set(_frontier(st, info['work_air'], _protected(info), pickup=True))
    cells = {p for p in cells if not is_protected_cell(p)}
    material = 'gravel' if item == 'flint' else 'obsidian'
    names = {bare(cache.peek_block(p, dimension=dim).get('name')) for p in cells}
    casting = item == 'obsidian' and state.count('water_bucket') > 0
    # Unknown faces justify one small probe; fresh negative observations avoid blind redispatch.
    if '' in names or material in names or (casting and 'lava' in names):
        return True
    memo = memo_for(state)
    if any(row.block == material and row.pos in cells for row in memo.query(material, dimension=dim)):
        return True
    return casting and any(row.pos in cells for row in memo.query('lava_source', dimension=dim))


def _stance_scope(goal, info, st):
    return f'{mine_work_scope(goal, info)}:stance:{block_cell(st["pos"])}'


def _holding_pick(held):
    return bare((held or {}).get('name')).endswith('_pickaxe')


def _fresh_bag(ex, state):
    state.invalidate_inventory()
    return state.refresh_inventory(ex.client)


def _uninterrupted(result):
    if result.get('interrupted_by') or result.get('dimension_changed'):
        raise Replan('封口矿段材料作业被中断')


def _read_air(ex, air, cell):
    return _read(ex, (cell,))[cell] if cell in air else {}


def _reach(ex, st, cell, air, *, fluid=False):
    # Check the center ray for fluid use; a face ray is admissible for a solid cut.
    return can_reach_block(ex, st, cell, reach=STATION_EYE_REACH, passable=OPEN_AIR,
                           reject_waterlogged=True, face_fallback=not fluid,
                           read_block=lambda pos: _read_air(ex, air, pos))


def _fresh_lava(ex, cell):
    return _lava_source(observe_block(ex, cell, force=True))


def _wall(snap, cell):
    # Require named, stable full blocks, not an occlusion mask, for every liquid barrier.
    return _bury_full(snap[cell]) or bare(snap[cell].get('name')) in ('obsidian', 'crying_obsidian')


def _enclosed(ex, cell, air, *, low_roof=False):
    faces = _faces(cell)
    snap = _read(ex, (cell, *faces))
    return snap[cell] if (
        _wall(snap, _up(cell, -1))
        and any(p in air and is_open_air_block(snap[p]) for p in faces)
        and (not low_roof or _bury_full(snap[_up(cell)]))
        and all(_wall(snap, p) or (p in air and is_open_air_block(snap[p])) for p in faces)
    ) else {}


def _cast_pair(ex, st, lava, air, protected):
    """A water cell with a solid base and sides, except the shared lava face.

    The mouth leads upwards into verified air. Even if aborted after the pour,
    neither water nor the converted source can flow onto a tread or exit.
    """
    for water in _faces(lava)[:4]:
        if water in protected or is_protected_cell(water) or overlaps_player_aabb(st['pos'], water):
            continue
        ceiling = _up(water)
        if ceiling not in air:
            continue
        faces = _faces(water)
        snap = _read(ex, (water, *faces, *_faces(lava)))
        if (not is_open_air_block(snap[water]) or not is_open_air_block(snap[ceiling])
                or not all(_wall(snap, p) for p in faces if p not in (lava, ceiling))
                or not _wall(snap, _up(lava, -1))
                or not all(_wall(snap, p) or (p in air and is_open_air_block(snap[p]))
                           for p in _faces(lava) if p != water)):
            continue
        # The official bucket endpoint targets the floor's top when given the air cell.
        x, y, z = water
        if (_fresh_lava(ex, lava) and _reach(ex, st, water, air, fluid=True)
                and ray_clear_to_point(ex, eye_pos(st), (x + .5, y + .01, z + .5),
                                       passable=OPEN_AIR, reject_waterlogged=True,
                                       read_block=lambda pos: _read_air(ex, air, pos))):
            return water
    return None


class _Worksite:
    def __init__(self, ex, state, st, info):
        self.ex, self.state = ex, state
        self.here, self.epoch = block_cell(st['pos']), ex._preempt_epoch
        self.air, self.protected = set(info['work_air']), _protected(info)
        self.scope, self.root = info['scope'], info['pos']

    def live(self, item=None):
        ex, state = self.ex, self.state
        st = state.refresh_status(ex.client, max_age_s=0)
        info = mine_shelter_at_stance(state, st)
        if (ex._preempt_epoch != self.epoch or info is None or info['scope'] != self.scope
                or info['pos'] != self.root or block_cell(st['pos']) != self.here
                or (state.safety_intent or {}).get('severity') == 'urgent'
                or not _ready(state, st, info, item, client=ex.client)):
            raise Replan('封口矿段站位、物料、出口耐久或安全条件变化')
        if not check_mine_seals(ex, state, info):
            raise Replan('封口矿段的原封口不再完好')
        floors = {_up(p, -1) for p in info['mine_cells']}
        clear = {p for cell in info['mine_cells'] for p in (cell, _up(cell))}
        snap = _read(ex, (*floors, *clear))
        if not all(_wall(snap, p) for p in floors) or not all(is_open_air_block(snap[p]) for p in clear):
            raise Replan('未确认矿内原路全程干燥、承重且净空')
        return st, info

    def record_open_cell(self, cell):
        _, info = self.live()
        if not is_open_air_block(_enclosed(self.ex, cell, self.air)):
            raise Replan('材料移除后未确认封闭的干燥空格')
        if cell not in self.air:
            self.air.add(cell)
            info['work_air'] += (cell,)
            self.state.set_sealed_shelter(info)

    def targets(self, st, *, pickup):
        return [cell for cell in _frontier(st, self.air, self.protected, pickup=pickup)
                if not is_protected_cell(cell)]

    def take_lava(self, st, cell):
        ex, state = self.ex, self.state
        if (bare(_enclosed(ex, cell, self.air).get('name')) != 'lava'
                or not _fresh_lava(ex, cell) or not _reach(ex, st, cell, self.air, fluid=True)):
            return False
        lava_before, empty_before = state.count('lava_bucket'), state.count('bucket')
        try:
            evidence = yield from use_item_on(ex, state, cell, 'bucket', stop_on=_STOP)
        except Replan as err:
            if failure(err)[0] != 'cannot_interact':
                raise
            self.live('lava_bucket')
            _fresh_bag(ex, state)
        else:
            _uninterrupted(evidence['receipt'])
        now = (state.count('lava_bucket'), state.count('bucket'))
        if now == (lava_before, empty_before) and _fresh_lava(ex, cell):
            return False  # An unchanged source can be deferred; never claim a bucket by receipt alone.
        if now != (lava_before + 1, empty_before - 1):
            raise Replan('未确认空桶转成所需的岩浆桶')
        self.record_open_cell(cell)
        card_hit('C-986', '原地装取封闭矿段的独立岩浆源')
        return True

    def cast(self, lava, water):
        ex, state = self.ex, self.state
        full, empty = state.count('water_bucket'), state.count('bucket')
        evidence = yield from use_item_on(ex, state, water, 'water_bucket', stop_on=_STOP)
        receipt = evidence['receipt']
        _uninterrupted(receipt)
        if (receipt.get('changed') is False or receipt.get('target', list(water)) != list(water)
                or state.count('water_bucket') != full - 1 or state.count('bucket') != empty + 1):
            raise Replan('未确认水桶倒进已隔离的凹槽')
        for attempt in range(5):
            st, _ = self.live('obsidian')
            converted = bare(_read(ex, (lava,))[lava].get('name')) == 'obsidian'
            if converted or attempt == 4:
                break
            yield rec('wait_obsidian_cast', pos=list(lava))
            sleep(.15)
        source = observe_block(ex, water, force=True)
        if (bare(source.get('name')) != 'water' or str((source.get('properties') or {}).get('level')) != '0'
                or not _reach(ex, st, water, self.air, fluid=True)):
            raise Replan('未确认原地可回收凹槽内的水源')
        evidence = yield from use_item_on(ex, state, water, 'bucket', stop_on=_STOP)
        _uninterrupted(evidence['receipt'])
        self.live('obsidian')
        if (not is_open_air_block(_read(ex, (water,))[water]) or state.count('water_bucket') != full
                or state.count('bucket') != empty):
            raise Replan('未确认凹槽干燥且水桶收回')
        if converted:
            self.record_open_cell(water)
            card_hit('C-986', '隔离凹槽内原地浇铸黑曜石并收回水源')
        return converted

    def place_gravel(self, st, cell):
        ex, state = self.ex, self.state
        # A one-high recess off the route remains safe even if the place is the last action.
        if (overlaps_player_aabb(st['pos'], cell)
                or not is_open_air_block(_enclosed(ex, cell, self.air, low_roof=True))
                or not _reach(ex, st, cell, self.air)):
            return False
        with track_local_mutation(ex, state, cell, kind='place'):
            result = ex.place('gravel', pos=list(cell), stop_on=_STOP, retries=0)
        yield rec('place', result, item='gravel', pos=list(cell))
        _uninterrupted(result)
        self.live('flint')
        if bare(_enclosed(ex, cell, self.air).get('name')) != 'gravel':
            raise Replan('未确认砂砾留在干燥的离路凹槽')
        return True

    def roll_gravel(self, st, info, cells, snap):
        pockets = [cell for cell in cells if is_open_air_block(snap[cell])]
        if pockets:
            for cell in pockets:
                if (yield from self.place_gravel(st, cell)):
                    return (yield from self.dig(cell, 'flint', 'gravel'))
            return False
        if not _picks(self.state, info['exit_pick_uses'] + 1):
            return False
        # Keep the eye-distance ordering within each level, but prefer foot-level walls.
        for cell in sorted(cells, key=lambda cell: cell[1] != self.here[1]):
            name = bare(snap[cell].get('name'))
            if name in _RECESS_ROCK and (yield from self.dig(cell, 'flint', name, recess=True)):
                st, _ = self.live('flint')
                return ((yield from self.place_gravel(st, cell))
                        and (yield from self.dig(cell, 'flint', 'gravel')))
        return False

    def dig(self, cell, item, material, *, recess=False):
        ex, state = self.ex, self.state
        st, info = self.live(item)
        before = _enclosed(ex, cell, self.air, low_roof=recess)
        if (bare(before.get('name')) != material or before.get('diggable') is False
                or (recess and overlaps_player_aabb(st['pos'], cell))
                or not _reach(ex, st, cell, self.air)):
            return False
        inv = _fresh_bag(ex, state)
        using_pick = item == 'obsidian' or recess
        if using_pick:
            reserve = info['exit_pick_uses'] + 1
            picks = _picks(state, reserve) if recess else _picks(state, reserve, _OBSIDIAN_PICKS)
            if not picks:
                if recess:
                    return False
                raise Replan('没有保留出口耐久后仍可用的钻石级镐')
            tool = yield from prepare_mining_pick(ex, state, allowed=picks, stop_on=lambda: _STOP)
        else:
            tool = 'hand'  # Use the current hand without auto-selecting a Silk Touch shovel.
            held = inv.get('held')
            silk = _has_silk_touch(held)
            if silk or _holding_pick(held):
                if not silk:
                    card_hit('C-1108', '挖砂砾前换下镐，保留撤离耐久')
                result = ex.equip('cobblestone', stop_on=_STOP)
                yield rec('equip', result, item='cobblestone')
                _uninterrupted(result)
                if bare((_fresh_bag(ex, state).get('held') or {}).get('name')) != 'cobblestone':
                    raise Replan('采燧石前未确认换下镐或精准采集工具')
        st, info = self.live(item)
        if using_pick:
            held = state.inventory.get('held') or {}
            if (bare(held.get('name')) != tool
                    or (stack_remaining_durability(held) or 0) <= info['exit_pick_uses']):
                raise Replan('未确认主手镐仍可保留出口耐久')
        elif _holding_pick(state.inventory.get('held')) or _has_silk_touch(state.inventory.get('held')):
            raise Replan('采燧石前主手仍持有镐或精准采集工具')
        block = _enclosed(ex, cell, self.air, low_roof=recess)
        if (bare(block.get('name')) != material or block.get('diggable') is False
                or block.get('harvest_tool_ok') is False or not _reach(ex, st, cell, self.air)):
            return False
        if recess:
            # Section reads can omit dig/harvest metadata. Confirm it with the equipped pick.
            target = observe_block(ex, cell, force=True)
            if (bare(target.get('name')) != material or target.get('diggable') is not True
                    or target.get('harvest_tool_ok') is not True or not _bury_full(target)
                    or overlaps_player_aabb(st['pos'], cell) or is_protected_cell(cell)):
                return False
            card_hit('C-1108', '原地开凿一格高的封闭砂砾凹槽')
        if not recess:
            counts = state.count(item), state.count(material)
        with track_local_mutation(ex, state, cell, kind='dig'):
            result = ex.dig(list(cell), tool=tool, collect=False, stop_on=_STOP, retries=0)
        yield rec('dig', result, pos=list(cell), item=material)
        _uninterrupted(result)
        self.record_open_cell(cell)
        if result.get('warning'):
            raise Replan(f'材料挖掘工具未确认：{result["warning"]}')
        if recess:
            return True
        for attempt in range(7):
            self.live()
            _fresh_bag(ex, state)
            if state.count(item) > counts[0]:
                card_hit('C-986', f'未离开封闭落脚格并确认 {item} 入包')
                return True
            if state.count(material) > counts[1]:
                return True  # A gravel roll, not a flint success; only reuse recovered stock.
            if attempt < 6:
                yield rec('wait_mine_material_drop', pos=list(cell), item=item)
                sleep(.15)
        if item == 'flint':
            return False  # No confirmed pickup; the enclosing bounded probe can defer the material.
        raise Replan(f'目标格已清空，未确认原地拾取 {item} 或 {material}')


@register
class NightMineMaterials(Skill):
    name = 'night_mine_materials'
    description = '只在已封闭矿道内原地取岩浆、黑曜石或燧石'
    goal = 'acq:night_mine:{item}'
    verified = 'offline'
    params = {'item': Param(str, '材料', choices=_ITEMS),
              'count': Param(int, '背包目标总数', default=1, min=1, max=4)}
    _mine_scope = None

    @classmethod
    def failure_scope(cls, goal, state):
        if ':mine_shelter:' not in goal and (info := mine_shelter_at_stance(state)) is not None:
            return _stance_scope(goal, info, state.st)
        return goal

    @property
    def attempted_scope(self):
        return self._mine_scope or self.goal

    @classmethod
    def blocked(cls, state):
        info = mine_shelter_at_stance(state)
        if info is None or not _ready(state, state.st, info):
            return '只在有原封口、干燥落脚格和预留出口镐耐久的封闭矿段作业'
        return ''

    def can_start(self, state):
        st, item = state.st, self.args['item']
        info = mine_shelter_at_stance(state, st)
        return (info is not None and state.count(item) < self.args['count']
                and _ready(state, st, info, item) and _has_hint(state, st, info, item))

    def run(self, ex, state):
        item, count = self.args['item'], self.args['count']
        self._deferred = False
        _fresh_bag(ex, state)
        if state.count(item) >= count:
            return
        st = state.refresh_status(ex.client, max_age_s=0)
        info = mine_shelter_at_stance(state, st)
        self._mine_scope = _stance_scope(self.goal, info, st) if info is not None else None
        if info is None:
            raise Replan('没有仍在其中的已封闭矿段')
        if not _ready(state, st, info, item, client=ex.client):
            raise Replan('封口矿段安全条件或材料前置已变化')
        work = _Worksite(ex, state, st, info)
        material = {'lava_bucket': 'lava', 'obsidian': 'obsidian', 'flint': 'gravel'}[item]
        for _ in range(_GRAVEL_TRIES if item == 'flint' else count - state.count(item)):
            st, info = work.live()
            if not _ready(state, st, info, item, client=ex.client):
                break
            cells = work.targets(st, pickup=item != 'lava_bucket')
            snap = voxel_cache_for(state).get_blocks_batch(
                ex.client, cells, dimension=info['dim'], force=True, name_only=True, ttl_s=self.cooldown_s,
            )
            progressed = False
            for cell in cells:
                if bare(snap[cell].get('name')) != material:
                    continue
                if item == 'lava_bucket':
                    progressed = yield from work.take_lava(st, cell)
                else:
                    progressed = yield from work.dig(cell, item, material)
                if progressed:
                    break
            if not progressed and item == 'obsidian' and state.count('water_bucket'):
                for cell in cells:
                    if (bare(snap[cell].get('name')) == 'lava' and _reach(ex, st, cell, work.air, fluid=True)
                            and (water := _cast_pair(ex, st, cell, work.air, work.protected)) is not None):
                        if (yield from work.cast(cell, water)):
                            progressed = yield from work.dig(cell, item, material)
                        break
            if not progressed and item == 'flint' and state.count('gravel'):
                progressed = yield from work.roll_gravel(st, info, cells, snap)
            if state.count(item) >= count:
                return
            if not progressed:
                break
        if item in _OPTIONAL_ITEMS:
            _, info = work.live()
            info['material_retry_at'] = {**info.get('material_retry_at', {}), item: monotonic() + _OPTIONAL_RETRY_S}
            state.set_sealed_shelter(info)
            self._deferred = True
            if item == 'flint':
                card_hit('C-1108', '本封口矿段未能补燧石，挂起 120 秒')
            card_hit('C-1229', f'封口矿段缺 {item}，延后补料并让行夜矿')
            yield rec('night_mine_material_deferred', item=item, retry_after_s=_OPTIONAL_RETRY_S,
                      searched_volume=_SEARCHED_VOLUME)
            return
        raise EnvBlocked(f'封口矿段原地未能补足 {item}', missing_predicate=f'night_mine_{item}',
                         searched_volume=_SEARCHED_VOLUME,
                         wake_on='cooldown', retry_after_s=self.cooldown_s)

    def verify_done(self, state, before_counts):
        item = self.args['item']
        if self._deferred or state.count(item) >= self.args['count']:
            return ''
        return f'背包未达到 {item} 的目标总数'
