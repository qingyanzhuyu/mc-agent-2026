"""Same-world sheep observations and dry daylight stances for bed wool."""
from dataclasses import dataclass
from math import dist, isfinite
from time import monotonic

from ..runtime import Replan
from .items import bare, is_clear_space
from .mine_return import _ceiling_cells, is_in_known_mine, recorded_mine_waypoints
from .nav_control import _full
from .night_shelter import _is_waterlogged, _night_work_blocker, is_night_shelter_window, shelter_at_stance
from .shelter_terrain import needs_dry_state, shelter_blocks
from .sightline import Point3, block_cell, feet_pos, point3
from .survival_camp import _can_sleep_now
from .world_memo import memo_for

WOOL_RADIUS = 24
WOOL_CLEARANCE = 12
WOOL_SIGHTING_S = 10.0


@dataclass(frozen=True, slots=True)
class WoolOpportunity:
    exit_pos: Point3 | None = None


def wool_sheep(ent):
    # §3.5 does not guarantee sheep color, age or shearing state.
    if (bare(ent.get("name")) != "sheep" or type(ent.get("id")) is not int
            or bare(ent.get("dimension")) not in ("", "overworld")
            or any(ent.get(flag) is True for flag in ("baby", "is_baby", "sheared", "is_sheared"))
            or ent.get("alive") is False):
        return False
    hp = ent.get("health")
    if hp is not None and (type(hp) not in (int, float) or not isfinite(hp) or hp <= 0):
        return False
    try:
        point3(ent.get("pos"))
    except Replan:
        return False
    return True


def recent_sheep_scan(state, *, max_age_s=WOOL_SIGHTING_S):
    return max((s for s in state.recent_entity_observations(after=monotonic() - max_age_s)
                if not s.types or s.types & {"sheep", "animal"}), key=lambda s: s.observed_at, default=None)


def wool_hunt_blocker(state, st, *, dedicated, require_ground=True):
    if st.get("ready") is not True or st.get("alive") is not True:
        return "not_ready_or_alive"
    if (bare(st.get("dimension")) != "overworld" or st.get("is_day") is False
            or is_night_shelter_window(st) or _can_sleep_now(st) is not False):
        return "not_daylight"
    if (require_ground and st.get("on_ground") is not True) or st.get("held_controls") or st.get("is_sleeping"):
        return "no_grounded_stance"
    try:
        feet_pos(st)
    except Replan:
        return "no_grounded_stance"
    if type(st.get("health")) not in (int, float):
        return "health"
    if shelter_at_stance(state, st) is not None:
        return "shelter"
    return _night_work_blocker(state, st, clear_dist=WOOL_CLEARANCE, min_hp=14 if dedicated else 8)


def _mine_exits(state):
    if shaft := memo_for(state).get_mine_shaft(dimension="overworld"):
        x, y, z = shaft["entry"]
        yield x + 0.5, y, z + 0.5
    for trail in recorded_mine_waypoints(state):
        yield point3(trail[0])


def wool_opportunity(state, st, *, radius=WOOL_RADIUS, dedicated=True):
    scan = recent_sheep_scan(state)
    if scan is None or not scan.rows or wool_hunt_blocker(state, st, dedicated=dedicated):
        return None
    here = feet_pos(st)
    sheep = [e["pos"] for e in scan.rows if wool_sheep(e)]
    if not is_in_known_mine(state, here):
        return WoolOpportunity() if any(dist(here, pos) <= radius for pos in sheep) else None
    if not dedicated:
        return None
    entry = min((p for p in _mine_exits(state) if here[1] < p[1] and dist(here, p) <= WOOL_RADIUS
                 and any(dist(p, pos) <= radius for pos in sheep)), key=lambda p: dist(here, p), default=None)
    return WoolOpportunity(entry) if entry is not None else None


def hostile_near_segment(rows, start, end):
    delta = tuple(b - a for a, b in zip(start, end))
    length_sq = sum(d * d for d in delta)
    for ent in rows:
        if ent.get("type") != "hostile" or ent.get("alive") is False:
            continue
        offset = tuple(p - a for p, a in zip(ent["pos"], start))
        t = min(1.0, max(0.0, sum(a * b for a, b in zip(offset, delta)) / length_sq)) if length_sq else 0.0
        if sum((p - t * d) ** 2 for p, d in zip(offset, delta)) <= WOOL_CLEARANCE ** 2:
            return True
    return False


def surface_cell(state, client, pos, *, mine_mouth=False):
    x, y, z = cell = block_cell(pos)
    support, head = (x, y - 1, z), (x, y + 1, z)
    # A recorded exit may sit below a natural overhang. Its own two blocks must still be clear.
    ceiling = () if mine_mouth or any(block_cell(p) == cell for p in _mine_exits(state)) else _ceiling_cells(x, y, z)
    cells = [support, cell, head, *ceiling]
    blocks = shelter_blocks(client, cells, dimension="overworld", force=True,
                            needs_state=needs_dry_state, reason="wool_surface")
    return (_full(bare(blocks[support].get("name"))) and not any(_is_waterlogged(b) for b in blocks.values())
            and is_clear_space(blocks[cell]) and is_clear_space(blocks[head])
            and all(is_clear_space(blocks[c]) or bare(blocks[c].get("name")).endswith(("_log", "_leaves")) for c in ceiling))
