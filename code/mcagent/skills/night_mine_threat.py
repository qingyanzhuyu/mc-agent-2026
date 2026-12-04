"""Prove isolation from nearby mobs with official section geometry, not elevation alone."""
from math import dist
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import _move_coordinate, _move_position, _same_hostile
from .block_table import BLOCK_TABLE
from .combat_eval import _RELOG_THROUGH_COVER_MOBS
from .items import bare
from .sightline import block_cell, eye_pos, face_neighbors, voxel_line_cells
from .terrain_view import _index, _section

_EVIDENCE_AGE_S = 0.75
_MAX_SECTIONS = 8
_MAX_OPEN_CELLS = 512
_SIGHT_RADIUS = 8.0
_ORE_WALLS = frozenset(name for name in BLOCK_TABLE if name.endswith('_ore'))


def _hostiles(client, state, st, radius, scope):
    origin = tuple(st['pos'])
    now = monotonic()
    nearest = st['nearest_hostile']
    distance = nearest.get('dist')
    nearest_pos = nearest.get('pos')

    def matches_position(mob):
        return (_same_hostile(nearest, mob)
                and (not _move_coordinate(distance) or abs(dist(origin, mob['pos']) - distance) <= 0.5)
                and (not _move_position(nearest_pos) or dist(nearest_pos, mob['pos']) <= 0.5))

    for scan in state.recent_entity_observations(after=now - _EVIDENCE_AGE_S):
        if (scan.origin == origin and scan.radius >= radius and scan.types == {'hostile'}
                and any(matches_position(mob) for mob in scan.rows)):
            return scan.rows
    observe = getattr(client, 'get_entities', None)
    if not callable(observe):
        return ()
    try:
        result = observe(radius=radius, types=['hostile'])
    except ApiError:
        return ()
    rows = result.get('entities')
    if (result.get('ready') is False or not isinstance(rows, list) or len(rows) >= 40
            or not all(isinstance(mob, dict) and type(mob.get('id')) is int
                       and _move_position(mob.get('pos')) and bare(mob.get('name')) for mob in rows)
            or not any(_same_hostile(nearest, mob) for mob in rows)):
        return ()
    state.record_entity_observation(scope, now, origin, radius, ('hostile',), rows)
    return rows


def isolated_night_mine_hostiles(client, state, st, *, radius, min_dist, full_blocks):
    """Allow work only with a closed observed component and no near clear sightline.

    Explore every face-connected non-full voxel, even if a mob could not normally
    stand in it (climbing, swimming, small mobs). Unknown cells and exhausted bounds
    cannot prove a seal. A wall across a ray alone cannot rule out a path around it.
    """
    view = state.terrain_view
    if view is None or (state.safety_intent or {}).get('severity') == 'urgent':
        return False
    scope = state.world_scope()
    here = st['pos']
    mobs = _hostiles(client, state, st, radius, scope)
    if not mobs:
        return False
    sections = {}
    shaft_sections = None

    def belongs_to_verified_shaft(section):
        nonlocal shaft_sections
        if shaft_sections is None:
            info = state.get_sealed_shelter()
            shaft_sections = set()
            if (info and info.get('remembered_diamond_route') and info.get('scope') == scope
                    and block_cell(here) in info.get('mine_cells', ())
                    and not any(info.get(flag) for flag in ('opening', 'building', 'retreat', 'refuge_only'))):
                # A guarded ore dig records pending_cut BEFORE its final safety probe.
                # Expand only the read budget; the fresh closed-component proof still has to pass.
                air = info.get('work_air', ())
                shaft_sections.update(_section(cell) for cell in air)
                shaft_sections.update(_section(face) for cell in air for face in face_neighbors(cell))
        return section in shaft_sections

    def is_wall(name):
        # minecraft-data's collision='block' also includes partial shapes (e.g. chests).
        return name == 'occluded' or name in full_blocks or name in _ORE_WALLS

    def name_at(cell):
        section = _section(cell)
        if section not in sections:
            if len(sections) >= _MAX_SECTIONS and not belongs_to_verified_shaft(section):
                return None
            sections[section] = view.section_snapshot(section, dimension=scope[0], max_age_s=_EVIDENCE_AGE_S,
                                                      cache_only=client is None)
        names = sections[section]
        return names[_index(cell)] if names else None

    targets = set()
    eye = eye_pos(st)
    for mob in mobs:
        x, y, z = pos = mob['pos']
        distance = dist(here, pos)
        if distance > radius:
            continue
        if distance < min_dist or bare(mob['name']) in _RELOG_THROUGH_COVER_MOBS:
            return False
        targets.add(block_cell(pos))
        if distance <= _SIGHT_RADIUS:
            for dy in (0.25, 1.5):
                ray = voxel_line_cells(eye, (x, y + dy, z))
                if not any(is_wall(name_at(cell)) for cell in ray[:-1]):
                    return False
    if not targets:
        return False

    origin = block_cell(here)
    seen = {origin}
    frontier = [origin]
    open_count = 0
    while frontier:
        cell = frontier.pop()
        name = name_at(cell)
        solid = is_wall(name)
        if cell in targets or (not solid and name not in BLOCK_TABLE):
            return False
        if solid:
            continue
        open_count += 1
        if open_count > _MAX_OPEN_CELLS:
            return False
        for neighbor in face_neighbors(cell):
            if neighbor not in seen:
                seen.add(neighbor)
                frontier.append(neighbor)

    latest = state.st
    nearest = latest.get('nearest_hostile')
    isolated = (state.world_scope() == scope and latest.get('pos') == here
                and latest.get('ready') and latest.get('alive') and latest.get('on_ground')
                and nearest == st['nearest_hostile'] and not state.get_recent_hurt(max_age_s=4.0)
                and not state.in_safe_mode and (state.safety_intent or {}).get('severity') != 'urgent'
                and not any(latest.get(flag) for flag in ('in_water', 'submerged', 'in_lava', 'on_fire', 'in_vehicle')))
    if isolated and len(sections) > _MAX_SECTIONS:
        card_hit('C-1343', '原 C-1275：已核验的旧井跨区块段仍完整隔绝近敌')
    return isolated
