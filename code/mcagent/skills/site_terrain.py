"""Read-only section scans for skill approach, placement and construction sites."""
from __future__ import annotations

from itertools import chain

from ..cardhit import card_hit
from ..runtime import Replan, _is_unsafe_totem_landing_block
from .items import AIR, SkillTerrain, _extract_block_name, is_clear_space, is_safe_solid_floor, standing_cells
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist, feet_pos

_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_BEACON_OFFSETS = ((2, 0), (-2, 0), (0, 2), (0, -2), (3, 0), (-3, 0), (0, 3), (0, -3), (2, 2), (-2, -2), (0, 0))


def _volume(anchor, radius, heights):
    x, y, z = anchor
    return ((x + dx, y + dy, z + dz) for dy in heights
            for dx in range(-radius, radius + 1) for dz in range(-radius, radius + 1))


def _overlaps(cell, player):
    x, y, z = cell
    px, py, pz = player
    return x == px and z == pz and abs(y - py) <= 1


def _terrain_columns(ex, cells, heights):
    return SkillTerrain(ex, ((x, y + dy, z) for x, y, z in cells for dy in heights))


def _clear_placement(terrain, cell):
    x, y, z = cell
    return terrain.is_air(cell) and terrain.is_floor((x, y - 1, z))


def find_sniffer_place_site(ex, st, *, radius=3, need_two_air=False):
    player = block_cell(st["pos"])
    cells = [c for c in _volume(player, radius, (0, 1, -1)) if not _overlaps(c, player)]
    terrain = _terrain_columns(ex, cells, (-1, 0, 1) if need_two_air else (-1, 0))
    best = min(((x, y, z) for x, y, z in cells if terrain.is_air((x, y, z))
                and (not need_two_air or terrain.is_air((x, y + 1, z)))
                and terrain.is_floor((x, y - 1, z))
                and can_reach_block(ex, st, (x, y, z), reach=DIG_EYE_REACH)),
               key=lambda c: eye_to_block_dist(st, c), default=None)
    if best is not None and terrain.used_section:
        card_hit("C-489", "嗅探兽用区块段筛选放置点")
    return best


def find_archaeology_approach_cell(ex, target, st, *, radius=3, reach=STATION_EYE_REACH,
                                  water_passable=None, fallback_reach=None):
    tx, ty, tz = target
    cells = [c for c in _volume(target, radius, (0, -1, 1, -2, 2))
             if not (c[0] == tx and c[2] == tz and abs(c[1] - ty) <= 1)]
    terrain = SkillTerrain(ex, standing_cells(cells))

    def standable(c):
        if water_passable is None:
            return terrain.is_standable(c)
        x, y, z = c
        body, head = terrain.geometry(c), terrain.geometry((x, y + 1, z))
        if _extract_block_name(body) in water_passable and _extract_block_name(head) in water_passable:
            return True
        return terrain.is_floor((x, y - 1, z)) and is_clear_space(body) and is_clear_space(head)

    passable = AIR if water_passable is None else water_passable
    for max_reach in (reach,) if fallback_reach is None else (reach, fallback_reach):
        best = min((c for c in cells if standable(c)
                    and can_reach_block(ex, (c[0] + 0.5, float(c[1]), c[2] + 0.5), target,
                                        reach=max_reach, passable=passable)),
                   key=lambda c: eye_to_block_dist(st, c), default=None)
        if best is not None:
            if terrain.used_section:
                card_hit("C-489", "考古用区块段筛选接近站位")
            return best
    return None


def find_micro_village_place_site(ex, st, anchor, *, bed_footprint=False):
    player = block_cell(feet_pos(st))
    cells = list(_volume(anchor, 3, (0, -1, 1)))
    if bed_footprint:
        neighbors = ((x + dx, y, z + dz) for x, y, z in cells for dx, dz in _CARDINALS)
        terrain = _terrain_columns(ex, chain(cells, neighbors), (-1, 0, 1))
    else:
        terrain = _terrain_columns(ex, cells, (-1, 0))

    def space(c):
        return c != anchor and not _overlaps(c, player) and _clear_placement(terrain, c)

    def clear(c):
        if not space(c) or not can_reach_block(ex, st, c, reach=DIG_EYE_REACH):
            return False
        if not bed_footprint:
            return True
        x, y, z = c
        head_cells = ((x + dx, y, z + dz) for dx, dz in _CARDINALS)
        return terrain.is_air((x, y + 1, z)) and any(
            h != anchor and not _overlaps(h, player) and terrain.is_air(h)
            and terrain.is_air((h[0], y + 1, h[2])) and terrain.is_floor((h[0], y - 1, h[2]))
            for h in head_cells
        )

    best = min(((eye_to_block_dist(st, c), c) for c in cells if clear(c)), default=None)
    if best and terrain.used_section:
        card_hit("C-489", "区块段筛选微型村床位或钟位")
    return best[1] if best else None


def check_totem_pillar_base(ex, x, y, z, height):
    top_z_off = -(1 if (height - 1) % 2 == 0 else 0)
    cells = ((x + 1, y - 1, z), (x + 1, y - 1, z + top_z_off))
    terrain = SkillTerrain(ex, cells)
    for c in cells:
        name = terrain.name(c)
        landing = terrain.block(c) if name == "snow" else name
        if not is_safe_solid_floor(landing) or _is_unsafe_totem_landing_block(name):
            raise Replan(f"落点 {list(c)} 非安全实心地面（{name or 'unknown'}），禁止受控坠落")
    if terrain.used_section:
        card_hit("C-489", "区块段核验图腾高柱底部落点材质")


def obstruction_name(terrain, cell):
    name = terrain.name(cell)
    return name or ("occluded" if terrain.geometry_name(cell) == "occluded" else "")


def _sky_cells(x, y, z):
    return ((x, cy, z) for cy in range(y + 2, min(319, y + 64) + 1))


def _beacon_column_digs(terrain, site, unbreakable):
    digs = []
    for cell in _sky_cells(*site):
        name = obstruction_name(terrain, cell)
        if not name or name in AIR or name == "glass" or name.endswith("_stained_glass"):
            continue
        if name == "occluded" or name in unbreakable or cell[1] > site[1] + 5:
            return None
        digs.append(cell[1])
    return digs


def find_beacon_site(ex, st, *, unbreakable):
    fx, fy, fz = block_cell(feet_pos(st))
    sites = [(fx + dx, fy, fz + dz) for dx, dz in _BEACON_OFFSETS]
    terrain = SkillTerrain(ex, (cell for x, y, z in sites
                                for cell in chain(((x, y - 1, z),), _sky_cells(x, y, z))))
    best = None
    for site in sites:
        x, y, z = site
        if not terrain.is_floor((x, y - 1, z)):
            continue
        if (digs := _beacon_column_digs(terrain, site, unbreakable)) is None:
            continue
        best = site, digs
        if not digs:
            break
    if best is not None and terrain.used_section:
        card_hit("C-489", "信标候选承重与露天列批查")
    return best
