"""Bounded ore work at the current mine level, without opening the route back out."""
from time import monotonic

from ..runtime import Replan, is_mine_night_window
from .base import Param, Skill
from .camp_plan import full_without_pickup_stack
from .items import STONE_OR_BETTER_PICKS
from .mine_return import is_in_known_mine
from .mine_shelter import (
    _boundary_open, _picks, _up, mine_enclosed_branch, mine_shelter_at_stance,
    mine_work_ready,
)
from .mining import SOLID_SUPPORT, dry_footing
from .night_shelter import safe_for_night_work
from .ore_ledger import mine_reachable_ores_and_record
from .registry import register
from .sightline import block_cell
from .surface_return import return_pending

_IRON_PICKS = frozenset(('iron_pickaxe', 'diamond_pickaxe', 'netherite_pickaxe'))
_ORES = {item: frozenset((f'{ore}_ore', f'deepslate_{ore}_ore')) for item, ore in (
    ('coal', 'coal'), ('raw_copper', 'copper'), ('raw_iron', 'iron'), ('diamond', 'diamond'),
    ('lapis_lazuli', 'lapis'), ('redstone', 'redstone'),
)}
_BASIC = ('coal', 'raw_copper', 'raw_iron')
_ADVANCED = ('lapis_lazuli', 'redstone', 'diamond')
# One fishbone batch is limited to five cells per direction and four ore cuts.
# Leave 25 s of the 180 s allocation for the in-flight action (up to 20 s for
# the hop back to the spine) and mandatory breach repair.
_BRANCH_CUT_DEADLINE_S = 155.0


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


@register
class NightMineBranch(Skill):
    name = 'night_mine_branch'
    description = '在封口矿道按需求横向采矿，白天仅顺手采集原地安全矿面'
    goal = 'night_mine_branch:{item}'
    cooldown_s = 45
    params = {'item': Param(str, '本趟需要的矿产', default='prospect',
                            choices=('prospect', 'lapis_lazuli', 'redstone', 'raw_iron'))}

    @classmethod
    def blocked(cls, state):
        return '' if _source(state, state.st) is not None else '需要安全的封口矿道或白天已记录的矿梯'

    @classmethod
    def failure_scope(cls, goal, state):
        if goal.startswith(f'{cls.name}:') and (pos := state.st.get('pos')):
            return f'{goal}@{state.world_scope()}:{block_cell(pos)}'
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
        drops, picks = self._supplies(state, info, self.args['item'])
        return (not full_without_pickup_stack(state, drops) and (
            bool(_picks(state, 4, picks)) if info is st else mine_work_ready(state, st, info, picks, retry_exhausted=True)
        ))

    def run(self, ex, state):
        deadline = monotonic() + _BRANCH_CUT_DEADLINE_S
        st = state.refresh_status(ex.client, max_age_s=0)
        state.refresh_inventory(ex.client)
        info = _source(state, st)
        if info is None or not self.can_start(state):
            raise Replan('矿道不再满足安全作业条件')
        item = self.args['item']
        drops, picks = self._supplies(state, info, item)
        ores = frozenset().union(*(_ORES[drop] for drop in drops))
        before = state.count(item)
        self._attempted_scope = self.failure_scope(self.goal, state)
        if info is st:
            origin = block_cell(st['pos'])
            air = (origin, _up(origin))
            ceiling, _ = _boundary_open(ex, _up(origin, 2), air)
            if ceiling.get('name') not in SOLID_SUPPORT or not dry_footing(ex, origin, SOLID_SUPPORT):
                raise Replan('白天顺采也需要已确认的干燥覆盖矿梯')

            def safe_face(cell, _name):
                live = state.refresh_status(ex.client, max_age_s=0)
                return (monotonic() < deadline and _source(state, live) is live
                        and block_cell(live['pos']) == origin and cell[1] in (origin[1], origin[1] + 1)
                        and not _boundary_open(ex, cell, air)[1])

            changed = yield from mine_reachable_ores_and_record(
                ex, state, allow_scan=True, scan_radius=5, eligible_ores=ores, allowed_picks=picks,
                dig_guard=safe_face, skip_ore=lambda cell: not safe_face(cell, ''), max_mine=4,
            )
        else:
            changed = yield from mine_enclosed_branch(
                ex, state, info, ores=ores, picks=picks, deadline=deadline, level_only=True,
            )
        state.refresh_inventory(ex.client)
        if not changed or (item != 'prospect' and state.count(item) <= before):
            # Cool the actual end stance so another shortage or generic work gets the next turn.
            self._attempted_scope = self.failure_scope(self.goal, state)
            raise Replan('本批矿道没有取得所需矿产或新的安全支道')
