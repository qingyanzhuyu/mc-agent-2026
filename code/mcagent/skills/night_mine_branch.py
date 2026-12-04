"""Bounded ore work at the current mine level, without opening the route back out."""
from time import monotonic

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan, is_mine_night_window
from . import nav_control
from .base import Param, Skill
from .camp_plan import full_without_pickup_stack
from .items import STONE_OR_BETTER_PICKS, bare
from .mine_return import _dry_reentry_cells, is_in_known_mine
from .mine_shelter import (
    _boundary_open, _picks, _up, mine_enclosed_branch, mine_shelter_at_stance, mine_work_ready,
)
from .mining import CARDINALS, SOLID_SUPPORT, dry_footing
from .mining_terrain import mining_blocks
from .night_shelter import _is_solid_stable, safe_for_night_work
from .ore_ledger import mine_reachable_ores_and_record
from .registry import register
from .sightline import DIG_EYE_REACH, block_cell, eye_to_block_dist, foot_center
from .surface_return import return_pending
from .voxel_cache import voxel_cache_for

_IRON_PICKS = frozenset(('iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'))
_ORES = {item: frozenset((f'{ore}_ore', f'deepslate_{ore}_ore')) for item, ore in (
    ('coal', 'coal'), ('raw_copper', 'copper'), ('raw_iron', 'iron'), ('diamond', 'diamond'),
    ('lapis_lazuli', 'lapis'), ('redstone', 'redstone'),
    ('raw_gold', 'gold'),
)}
_BASIC = ('coal', 'raw_copper', 'raw_iron')
_ADVANCED = ('lapis_lazuli', 'redstone', 'diamond', 'raw_gold')
# One fishbone batch is limited to five cells per direction and four ore cuts.
# Leave 25 s of the 180 s allocation for the in-flight action (up to 20 s for
# the hop back to the spine) and mandatory breach repair.
_BRANCH_CUT_DEADLINE_S = 155.0
_DAY_SCAN_RADIUS = 5
NEARBY_BRANCH_ORE = 'nearby_branch_ore'
COVERED_MINE_STAIR = 'covered_mine_stair'
_UNCOVERED_STAIR = '白天顺采也需要已确认的干燥覆盖矿梯'
_UNCOVERED_STAIR_COOLDOWN_S = 30.0


def _stair_block():
    return EnvBlocked(
        _UNCOVERED_STAIR, missing_predicate=COVERED_MINE_STAIR,
        searched_volume='源脚格与紧邻的已记录干燥矿梯', wake_on='cell_or_inventory_changed',
    )


def covered_mine_stair_cooling(state, st):
    return ((pos := st.get('pos')) is not None and state.world_scope()[0] == 'overworld'
            and voxel_cache_for(state).is_unreachable(COVERED_MINE_STAIR, pos))


def _has_cover(ex, state, cell):
    roof = _up(cell, 2)
    block = mining_blocks(ex, (roof,), state=state, force=True).get(roof, {})
    return bare(block.get('name')) in SOLID_SUPPORT and _is_solid_stable(block)


def _step_under_cover(ex, state, st, origin):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    health, hurt_at = st['health'], state.last_hurt_at

    def checked_status():
        live = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or live['health'] < health or state.last_hurt_at > hurt_at or _source(state, live) is not live):
            raise Replan('顺采换位期间安全条件或会话已变化')
        return live

    x, y, z = origin
    # A lower tread with a roof exactly two blocks up would block entry at head height.
    for dy in (0, 1):
        for dx, dz in CARDINALS:
            target = (x + dx, y + dy, z + dz)
            dest = foot_center(target)
            if (not is_in_known_mine(state, dest, require_record=True)
                    or not _has_cover(ex, state, target)
                    or not _dry_reentry_cells(ex, target, (origin,))):
                continue
            if block_cell(checked_status()['pos']) != origin:
                raise Replan('顺采换位前已离开原矿梯格')
            yield from nav_control.control_step_to(ex, state, dest, max_steps=2,
                                                   stop_on=lambda: ('hurt', 'death'))
            live = checked_status()
            landed = block_cell(live['pos'])
            if landed == origin:
                continue
            if landed != target or not dry_footing(ex, target, SOLID_SUPPORT) or not _has_cover(ex, state, target):
                raise Replan('顺采换位后未确认预定的干燥覆盖矿梯')
            card_hit('C-1224', '白天露天矿梯移至已复核的紧邻覆盖踏格')
            return live
    return None


def _source(state, st):
    if return_pending(state) or not st.get('pos') or st.get('on_ground') is not True:
        return None
    if (shelter := mine_shelter_at_stance(state, st)) is not None:
        return shelter
    if (state.world_scope()[0] == 'overworld' and not is_mine_night_window(st)
            and st.get('food', 0) >= 18 and safe_for_night_work(state, st, clear_dist=12.0)
            and is_in_known_mine(state, st['pos'], require_record=True)):
        return st
    return None


def _local_face(st, origin, cell):
    return cell[1] in (origin[1], origin[1] + 1) and eye_to_block_dist(st, cell) <= DIG_EYE_REACH


def _day_ore_seen(state, st, ores):
    x, y, z = origin = block_cell(st['pos'])
    dim = state.world_scope()[0]
    names = {}
    if (view := state.terrain_view) is not None:
        r = _DAY_SCAN_RADIUS
        names = view.prefetch_names(
            ((bx, by, bz) for by in (y, y + 1)
             for bz in range(z - r, z + r + 1) for bx in range(x - r, x + r + 1)),
            dimension=dim, opaque=True,
        )
        if any(name in ores and _local_face(st, origin, cell) for cell, name in names.items()):
            return True
    # Only fill gaps with point observations; a newer section can mask or replace an old ore.
    return any(cell not in names and _local_face(st, origin, cell)
               for cell in voxel_cache_for(state).observed_positions(
                   ores, dimension=dim, origin=st['pos'], radius=_DAY_SCAN_RADIUS, after=0,
               ))


def _eligible_ores(drops):
    return frozenset().union(*(_ORES[drop] for drop in drops))


def _supplies_ready(state, st, info, drops, picks, *, client=None):
    if full_without_pickup_stack(state, drops):
        return False
    if info is st:
        return bool(_picks(state, 4, picks))
    if info.get('mining_exhausted'):
        card_hit('C-1130', '封口矿段已确认耗尽，跳过支道派发')
        return False
    return mine_work_ready(state, st, info, picks, client=client, branch=True)


@register
class NightMineBranch(Skill):
    name = 'night_mine_branch'
    description = '在封口矿道按需求横向采矿，白天仅顺手采集原地安全矿面'
    goal = 'night_mine_branch:{item}'
    cooldown_s = 45
    params = {'item': Param(str, '本趟需要的矿产', default='prospect',
                            choices=('prospect', 'lapis_lazuli', 'redstone', 'raw_iron')),
              'deepen': Param(bool, '沿已确认封口继续下探', default=False, internal=True)}

    @classmethod
    def blocked(cls, state):
        st = state.st
        info = _source(state, st)
        if info is st and covered_mine_stair_cooling(state, st):
            return _UNCOVERED_STAIR
        return '' if info is not None else '需要安全的封口矿道或白天已记录的矿梯'

    @classmethod
    def failure_scope(cls, goal, state):
        st = state.st
        if goal.startswith(f'{cls.name}:') and '@' not in goal and (pos := st.get('pos')):
            if (info := _source(state, st)) is None:
                return goal
            key = f"{cls.name}:{'day_ore' if info is st else 'sealed'}"
            return f'{key}@{state.world_scope()}:{block_cell(pos)}'
        return goal

    @property
    def attempted_scope(self):
        return getattr(self, '_attempted_scope', self.goal)

    def _supplies(self, state, info, item):
        if item == 'prospect':
            # Prefer stone for terrain; allow strong picks to harvest the higher-tier ores.
            drops = _BASIC + (_ADVANCED if _picks(state, info.get('exit_pick_uses', 0) + 1, _IRON_PICKS) else ())
            picks = STONE_OR_BETTER_PICKS
        else:
            drops = (item,)
            picks = _IRON_PICKS if item in _ADVANCED else STONE_OR_BETTER_PICKS
        return drops, picks

    def can_start(self, state):
        st = state.st
        if (info := _source(state, st)) is None:
            return False
        if info is st and covered_mine_stair_cooling(state, st):
            return False
        drops, picks = self._supplies(state, info, self.args['item'])
        if not _supplies_ready(state, st, info, drops, picks):
            return False
        if info is st and not _day_ore_seen(state, st, _eligible_ores(drops)):
            card_hit('C-1107', '白天矿梯近场无对应矿面，跳过顺采派发')
            return False
        return True

    def run(self, ex, state):
        deadline = monotonic() + _BRANCH_CUT_DEADLINE_S
        st = state.refresh_status(ex.client, max_age_s=0)
        state.refresh_inventory(ex.client)
        info = _source(state, st)
        if info is None:
            raise Replan('矿道不再满足安全作业条件')
        item = self.args['item']
        drops, picks = self._supplies(state, info, item)
        if not _supplies_ready(state, st, info, drops, picks, client=ex.client):
            raise Replan('矿道不再满足安全作业条件')
        ores = _eligible_ores(drops)
        before = state.count(item)
        self._attempted_scope = self.failure_scope(self.goal, state)
        if info is st:
            origin = block_cell(st['pos'])
            if covered_mine_stair_cooling(state, st):
                raise _stair_block()
            dry = dry_footing(ex, origin, SOLID_SUPPORT)
            if not dry or not _has_cover(ex, state, origin):
                moved = (yield from _step_under_cover(ex, state, st, origin)) if dry else None
                if moved is None:
                    voxel_cache_for(state).mark_unreachable(
                        COVERED_MINE_STAIR, origin, ttl_s=_UNCOVERED_STAIR_COOLDOWN_S,
                    )
                    card_hit('C-1224', '白天源脚格无可确认的紧邻覆盖踏格，同格冷却 30 秒')
                    raise _stair_block()
                st = moved
                origin = block_cell(st['pos'])
                self._attempted_scope = self.failure_scope(self.goal, state)
            air = (origin, _up(origin))

            scope = state.world_scope()
            found = ex.client.find_blocks(types=sorted(ores), radius=_DAY_SCAN_RADIUS, limit=24)
            blocks = found['blocks']
            if not any(bare(row.get('name')) in ores and _local_face(st, origin, block_cell(row['pos']))
                       for row in blocks):
                live = state.refresh_status(ex.client, max_age_s=0)
                if state.world_scope() != scope or _source(state, live) is not live or block_cell(live['pos']) != origin:
                    raise Replan('顺采探查时已离开原安全矿梯格')
                card_hit('C-1107', '白天原地实扫无对应矿面，共享当前脚格挂起')
                raise EnvBlocked(
                    '白天矿梯近场未见所需的暴露矿面', missing_predicate=NEARBY_BRANCH_ORE,
                    searched_volume='矿梯脚格与头格高度、半径 5 格内的顺采范围',
                    wake_on='cell_or_inventory_changed',
                )
            voxel_cache_for(state).ingest_find_blocks(found, dimension=scope[0], client=ex.client)

            def safe_face(cell, _name):
                live = state.refresh_status(ex.client, max_age_s=0)
                return (monotonic() < deadline and _source(state, live) is live
                        and block_cell(live['pos']) == origin and cell[1] in (origin[1], origin[1] + 1)
                        and not _boundary_open(ex, cell, air)[1])

            changed = yield from mine_reachable_ores_and_record(
                ex, state, blocks=blocks, eligible_ores=ores, allowed_picks=picks,
                dig_guard=safe_face, skip_ore=lambda cell: not safe_face(cell, ''), max_mine=4,
            )
        else:
            origin = block_cell(st['pos'])
            actions_before = ex.n_actions
            changed = yield from mine_enclosed_branch(
                ex, state, info, ores=ores, picks=picks, deadline=deadline, level_only=not self.args['deepen'],
            )
            if changed:
                card_hit('C-1338', '按剩余封口料及镐耐久确认封口同层支道有进展')
            # A batch that moved or cut may have stopped for a transient reason.
            if (not changed and ex.n_actions == actions_before
                    and state.world_scope() == info['scope'] and state.is_in_sealed_shelter()
                    and block_cell(state.pos) == origin):
                info['mining_exhausted'] = True
                state.set_sealed_shelter(info)
                card_hit('C-1130', '封口内原地无可开支道，按脚格共享挂起所有矿种')
                raise EnvBlocked(
                    '封口矿段原地无所需矿面或可安全开挖的同层支道',
                    missing_predicate=NEARBY_BRANCH_ORE,
                    searched_volume='当前封口脚格的同层支道与半径 5 格内的矿面',
                    wake_on='cell_or_inventory_changed',
                )
        state.refresh_inventory(ex.client)
        if not changed or (item != 'prospect' and state.count(item) <= before):
            # Cool the actual end stance, without transferring a daytime block to sealed work.
            self._attempted_scope = self.failure_scope(self.goal, state)
            raise Replan('本批矿道没有取得所需矿产或新的安全支道')
