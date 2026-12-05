"""Resume C-589 fishbones on the confirmed primary-shaft floor."""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import Replan
from .mine_return import recorded_mine_waypoints
from .mine_shaft import DIAMOND_LAYER_Y, shaft_waypoints
from .ore_ledger import _walk_edge
from .sightline import block_cell, foot_center
from .world_memo import memo_for


SHAFT_TREAD_JOIN_RADIUS = 7
DIAMOND_RIB_SPACING = 2  # C-1259: diamond ribs only; shared/iron spacing remains three.
DEEP_DIAMOND_Y = -54
DEEP_DIAMOND_RIB_LENGTH = 24
DEEP_DIAMOND_RIB_SPACING = 3
DEEP_DIAMOND_MIN_CUTS = 120


def mark_deep_diamond_rib():
    card_hit("C-1584", "深层鱼骨支道满 24 格")


def primary_diamond_spine(shaft):
    if shaft is None or shaft["lowest_y"] > DIAMOND_LAYER_Y:
        return []
    return list(map(block_cell, shaft.get("diamond_spine") or (shaft["lowest_pos"],)))


def spine_rejoin(state, here, spine, working_path=(), saved_face=()):
    """Use only the walked rib and main spine, not a pathfinder shortcut across openings."""
    if here in spine:
        return spine[spine.index(here):]
    for trail in (working_path, saved_face, *reversed(tuple(recorded_mine_waypoints(state)))):
        cells = list(map(block_cell, trail))
        if here not in cells:
            continue
        i = cells.index(here)
        for j in range(i - 1, -1, -1):
            a, b = cells[j:j + 2]
            if a[1] != b[1] or abs(a[0] - b[0]) + abs(a[2] - b[2]) != 1:
                break
            if a in spine:
                return cells[i:j:-1] + spine[spine.index(a):]
    return []


def nearby_shaft_tread(here, route):
    """Bound the dry same-level join; never seek a route via the surface."""
    x, y, z = here
    tread = min((cell for cell in route if cell[1] == y),
                key=lambda cell: abs(x - cell[0]) + abs(z - cell[2]), default=None)
    if tread is None or (distance := abs(x - tread[0]) + abs(z - tread[2])) > SHAFT_TREAD_JOIN_RADIUS:
        return None
    if distance == SHAFT_TREAD_JOIN_RADIUS:
        card_hit("C-1005", "七格内找到同层主井踏格，纳入干路核验")
    return tread


def can_resume_primary_diamond_branch(state):
    st = state.st
    if state.world_scope()[0] != "overworld" or not st.get("pos"):
        return False
    shaft = memo_for(state).get_mine_shaft()
    spine = primary_diamond_spine(shaft)
    if not spine:
        return False
    here = block_cell(st["pos"])
    return bool(nearby_shaft_tread(here, shaft_waypoints(state, shaft, target_y=DIAMOND_LAYER_Y)) is not None
                or spine_rejoin(state, here, spine, saved_face=shaft.get("diamond_face", ())))


def walk_spine_rejoin(ex, state, route, *, scope, epoch):
    """Recheck each level edge before moving; old waypoints are not safety proof."""
    for dest in route[1:]:
        if not (yield from _walk_edge(
            ex, state, tuple(state.pos), foot_center(dest), dim=scope[0], scope=scope, epoch=epoch,
            reason="diamond_spine_resume", single_step=True,
        )):
            raise Replan(f"主井鱼骨旧支道在 {dest} 无法确认干燥退路，保留断点")
    if len(route) > 1:
        card_hit("C-968", "沿重新核验的旧支道踏格回到鱼骨断点")
