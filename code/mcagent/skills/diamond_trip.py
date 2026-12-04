"""Scope an active diamond trip and retain only observed dry treads across danger pauses."""
from dataclasses import dataclass
from itertools import pairwise
from math import dist
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import Replan
from .diamond_site import _stance_hazard
from .mine_return import _stair_edge
from .mine_shaft import saved_shaft_route, shaft_entry_cooling
from .sightline import Cell, block_cell, feet_pos
from .surface_return import confirmed_surface
from .world_memo import memo_for

DIAMOND_SHAFT_RESUME_Y = 16
DIAMOND_SHAFT_RETURN_RADIUS = 160.0


def diamond_trip_cell(state):
    st = state.st
    if st.get('ready') is not True or st.get('alive') is not True or state.world_scope()[0] != 'overworld':
        return None
    try:
        return block_cell(feet_pos(st))
    except Replan:
        return None


@dataclass(frozen=True, slots=True)
class DiamondResume:
    scope: tuple[str, int, int]
    entry: Cell | None
    tread: Cell
    heading: tuple[int, int] | None
    count: int


_RETRY = WeakKeyDictionary()


def diamond_resume(state):
    saved = _RETRY.get(state)
    if saved is None or (here := diamond_trip_cell(state)) is None:
        return None
    if saved.scope != state.world_scope() or state.count('diamond') >= saved.count:
        _RETRY.pop(state, None)
        return None
    if state.in_safe_mode or (state.safety_intent or {}).get('severity') == 'urgent' or _stance_hazard(state.st):
        return None
    if saved.entry is not None and here != saved.tread:
        if (dist(here, saved.entry) > DIAMOND_SHAFT_RETURN_RADIUS
                or shaft_entry_cooling(state, saved.entry, dimension='overworld')):
            return None
    elif saved.entry is None and dist(here, saved.tread) > 12.0:
        return None
    return saved


def consume_diamond_resume(state, resume):
    if resume is not None and _RETRY.get(state) is resume:
        del _RETRY[state]


class DiamondTrip:
    def __init__(self, state):
        self.scope = state.world_scope()
        shaft = memo_for(state).get_mine_shaft() if self.scope[0] == 'overworld' else None
        self.entry = block_cell(shaft['entry']) if shaft is not None else None
        self.tread = None
        self.heading = None
        self.surface_route = False
        self.waypoints = ()
        self.returned = False
        self.saved = False

    def protected(self, state):
        if self.scope != state.world_scope() or self.returned or (here := diamond_trip_cell(state)) is None:
            return False
        if self.tread is not None and here in (confirmed_surface(state), self.entry):
            self.returned = True
            return False
        if here[1] <= DIAMOND_SHAFT_RESUME_Y and self.tread is None:
            self.observe(state, here)
        return self.tread is not None

    def observe(self, state, here, *, waypoints=None, heading=None, surface_route=False):
        if (here[1] > DIAMOND_SHAFT_RESUME_Y or self.scope != state.world_scope() or self.returned
                or state.st.get('on_ground') is not True or _stance_hazard(state.st) or diamond_trip_cell(state) != here):
            return
        previous, self.tread = self.tread, here
        if heading is not None:
            self.heading = heading
        elif previous is not None and _stair_edge(previous, here):
            self.heading = (here[0] - previous[0], here[2] - previous[2])
        if waypoints:
            self.waypoints = waypoints
            self.surface_route = surface_route
            if surface_route:
                self.entry = block_cell(waypoints[0])
        elif self.entry is None and (shaft := memo_for(state).get_mine_shaft()) is not None:
            if here in saved_shaft_route(shaft) or here == block_cell(shaft['lowest_pos']):
                self.entry = block_cell(shaft['entry'])

    def remember(self, state, count):
        if self.saved or self.scope != state.world_scope() or self.returned or self.tread is None:
            return
        memo = memo_for(state)
        shaft = memo.get_mine_shaft()
        old_entry = block_cell(shaft['entry']) if shaft is not None else None
        heading = self.heading or (tuple(shaft['heading']) if shaft is not None else None)
        route = tuple(map(block_cell, self.waypoints))
        if len(route) > 1 and route[-1][1] <= DIAMOND_SHAFT_RESUME_Y and heading is not None:
            base = saved_shaft_route(shaft)
            if not self.surface_route and route[0] in base:
                route = (*base[:base.index(route[0])], *route)
            if ((self.surface_route or (base and route[0] == base[0])) and len(set(route)) == len(route)
                    and all(_stair_edge(a, b) for a, b in pairwise(route))):
                self.entry, low = route[0], route[-1]
                if self.entry != old_entry:
                    memo.set_mine_shaft(self.entry, lowest_pos=low, heading=heading, route=route)
                elif not base or low[1] < shaft['lowest_y']:
                    memo.update_mine_shaft(lowest_y=low[1], lowest_pos=low, heading=heading, route=route)
        self.saved = True
        _RETRY[state] = DiamondResume(self.scope, self.entry, self.tread, heading, count)
        card_hit('C-1343', f'原 C-1330：遇险保存原井口、已核验落脚 {self.tread} 和掘进方向 {heading}')
