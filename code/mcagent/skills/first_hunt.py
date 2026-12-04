"""Guarded first kills without chasing or exposing a two-block shelter entrance."""
from dataclasses import dataclass
from functools import cache
from math import dist
from time import monotonic

from ..cardhit import card_hit
from ..runtime import Replan, is_night_shelter_window
from .base import rec
from .block_table import BLOCK_TABLE
from .camp_plan import is_protected_cell
from .combat_materials import carried_sword
from .combat_scene import NIGHT_OPENING_MOBS, gate_reason
from .field import _ground_support, place_block, scan_entities
from .items import OPEN_AIR, PLACEABLE_BLOCKS, bare, best_axe, best_pickaxe
from .observations import observe_block
from .sightline import Cell, block_cell, can_reach_block, eye_pos, feet_pos, point3, voxel_line_cells
from .surface_return import is_underground

_SCAN = 14
_REACH = 3.1
_NEAR = 3.5
_TUNNEL_MOBS = NIGHT_OPENING_MOBS | {"husk", "drowned", "slime", "silverfish", "endermite"}


@dataclass(frozen=True, slots=True)
class Sighting:
    target: dict
    window: Cell | None = None
    plug: str | None = None


def first_hunt_weapon(state):
    return carried_sword(state) or best_axe(state)


def _candidate_windows(info, here):
    if not info or any(info.get(key) for key in (
        "opening", "building", "pending_cut", "retreat", "refuge_only", "hunt_window",
    )):
        return ()
    x, y, z = here
    plan = info.get("exit_plan") or {}
    plugs = plan.get("placed") or plan.get("seal_cells", ())
    return tuple(((x + dx, y + 1, z + dz), dx, dz)
                 for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                 if (x + dx, y + 1, z + dz) in plugs and (x + dx, y, z + dz) in plugs)


def _stance_safe(state, st):
    intent = state.safety_intent
    near = st.get("nearest_hostile") or {}
    soft_proximity = (isinstance(intent, dict) and intent.get("kind") == "flee"
                      and intent.get("severity") == "soft" and not intent.get("source")
                      and bare(intent.get("hostile")) == bare(near.get("name"))
                      and bare(near.get("name")) in _TUNNEL_MOBS)
    return (not gate_reason(state, st, min_health=12) and not state.active_escape_intent
            and not any(st.get(k) for k in ("held_controls", "dimension_changing"))
            and not state.get_in_wall() and not state.has_contact_fire(st)
            and not state.get_support().get("risk") and not state.get_recent_hurt(max_age_s=4)
            and (not intent or soft_proximity))


def first_hunt_hint(state, st, requested="any", *, verify_fire_live=False):
    """Nominate from recent observations; no mutation until a fresh scene proves safety."""
    from .night_shelter import shelter_at_stance

    near = st.get("nearest_hostile") or {}
    name, distance, eid = bare(near.get("name")), near.get("dist"), near.get("id")
    if (type(eid) is not int or eid <= 0 or type(distance) not in (int, float) or not 0 < distance <= _NEAR
            or name not in _TUNNEL_MOBS or requested not in ("any", name)
            or bare(st.get("dimension")) != "overworld" or not _stance_safe(state, st)
            or not first_hunt_weapon(state) or not st.get("pos")):
        return False
    if info := shelter_at_stance(state, st):
        return bool(state.is_in_sealed_shelter() and is_night_shelter_window(st) and name in NIGHT_OPENING_MOBS
                    and _candidate_windows(info, block_cell(st["pos"])))
    if is_underground(state, recorded_only=True):
        return True
    if st.get("is_day") is not True or name != "zombie":
        return False
    if verify_fire_live or _burning_zombie(near):
        return True
    return any(
        row["id"] == eid and _burning_zombie(row)
        for scan in state.recent_entity_observations(after=monotonic() - 1.5)
        for row in scan.rows
    )


def tunnel_hunt_seen(state, st):
    """A soft proximity retreat may be skipped only for a verified singleton observation."""
    if not is_underground(state, recorded_only=True):
        return False
    scan = next((scan for scan in state.recent_entity_observations(after=monotonic() - 1.5)
                 if scan.types == {"hostile"}), None)
    if scan is None or len(scan.rows) != 1 or dist(scan.origin, st["pos"]) + 12 > scan.radius:
        return False
    mob = scan.rows[0]
    return mob["id"] == (st.get("nearest_hostile") or {}).get("id") and dist(mob["pos"], st["pos"]) < _NEAR


def _rays(st, mob):
    # §4.6 checks two lines to the target's collision box. Use the living entity's observed base.
    x, y, z = point3(mob["pos"])
    name = bare(mob.get("name"))
    height = {"spider": 0.9, "skeleton": 1.99, "zombie": 1.95, "creeper": 1.7}.get(name, 1.8)
    eye = eye_pos(st)
    for fraction in (0.8, 0.5):
        aim = (x, y + fraction * height, z)
        yield dist(eye, aim), voxel_line_cells(eye, aim)[1:]


def _burning_zombie(row):
    # Base §3.5 rows need not provide entity fire metadata. Daylight or low HP alone is not proof.
    return bare(row.get("name")) == "zombie" and (row.get("on_fire") is True or row.get("burning") is True)


def _live(row):
    health = row.get("health")
    return row.get("alive") is not False and (health is None or type(health) in (int, float) and health > 0)


def _choose(ex, state, st, rows, requested, *, opening=None):
    from .night_shelter import _NIGHT_MINE_FULL_BLOCKS, shelter_at_stance

    if not 0 < len(rows) < 40 or _ground_support(ex, st, force=True) is not True:
        return None
    pos = feet_pos(st)
    info = shelter_at_stance(state, st)
    if info and not is_night_shelter_window(st):
        return None
    rows = [row for row in rows if _live(row)]
    if not rows or any(
        bare(row.get("name")) in ("evoker", "vex", "warden")
        or (bare(row.get("name")) == "creeper" and dist(pos, point3(row["pos"])) < 8)
        for row in rows
    ):
        return None

    @cache
    def block(cell):
        return observe_block(ex, cell, force=True)

    def name(cell):
        return bare(block(cell).get("name"))

    def full(cell):
        block_state = block(cell)
        return (name(cell) in _NIGHT_MINE_FULL_BLOCKS and block_state.get("waterlogged") not in (True, "true")
                and (block_state.get("properties") or {}).get("waterlogged") not in (True, "true"))

    tunnel = not info and is_underground(state, recorded_only=True)
    if opening is not None:
        windows = ((opening, 0, 0),)
    elif info:
        windows = _candidate_windows(info, block_cell(pos))
    elif tunnel or st.get("is_day") is True:
        windows = ((None, 0, 0),)
    else:
        return None
    for window, dx, dz in windows:
        plug = None
        if window is not None and opening is None:
            x, y, z = window
            old = name(window)
            if (is_protected_cell(window) or old not in PLACEABLE_BLOCKS or not full(window)
                    or block(window).get("diggable") is False
                    or (BLOCK_TABLE[old].min_pickaxe and not best_pickaxe(state))
                    or not all(full(cell) for cell in ((x, y - 1, z), (x, y + 1, z),
                                                       (x - dz, y, z + dx), (x + dz, y, z - dx)))
                    or name((x + dx, y, z + dz)) not in OPEN_AIR or not state.count(old)
                    or not can_reach_block(ex, st, window, read_block=block)):
                continue
            plug = old
        if window is None and len(rows) != 1:
            continue
        allowed = NIGHT_OPENING_MOBS if window is not None else _TUNNEL_MOBS
        for target in rows:
            species = bare(target.get("name"))
            if (species not in allowed or requested not in ("any", species)
                    or dist(pos, point3(target["pos"])) > _NEAR or abs(target["pos"][1] - pos[1]) >= 1
                    or (window is None and not tunnel and not _burning_zombie(target))):
                continue
            if not any(length <= _REACH and (window is None or window in ray)
                       and all(cell == window or name(cell) in OPEN_AIR for cell in ray)
                       for length, ray in _rays(st, target)):
                continue
            if all(other is target or all(any(cell != window and full(cell) for cell in ray)
                                          for _, ray in _rays(st, other)) for other in rows):
                return Sighting(target, window, plug)
    return None


def reclose_hunt_window(ex, state, info):
    """Reclose in the current skill, or on the next shelter dispatch after preemption."""
    from .night_shelter import shelter_at_stance, shelter_hazard

    cell, item, world = info["hunt_window"]
    connection = state.connection_epoch

    def check(st):
        live = shelter_at_stance(state, st)
        if (state.world_scope() != world or state.connection_epoch != connection or live is None
                or live.get("hunt_window") != info["hunt_window"] or st.get("alive") is not True
                or st.get("on_ground") is not True or shelter_hazard(state, st)
                or not can_reach_block(ex, st, cell)):
            raise Replan("无法安全原地补封战斗窗口")

    def sealed(*_):
        live = state.get_sealed_shelter()
        if live is not None and live.pop("hunt_window", None) == info["hunt_window"]:
            state.set_sealed_shelter(live)

    st = state.refresh_status(ex.client, max_age_s=0)
    check(st)
    block = bare(observe_block(ex, cell, force=True).get("name"))
    if block != item:
        yield from place_block(ex, state, item, cell, check_status=check, on_confirmed=sealed)
    sealed()
    card_hit("C-1343", "原 C-1298：复核补封首杀窗口，恢复完整掩体")


def first_hunt(ex, state, requested):
    from .night_shelter import shelter_at_stance

    st = state.refresh_status(ex.client, max_age_s=0)
    if not first_hunt_hint(state, st, requested, verify_fire_live=True):
        return False
    scope = state.world_scope(), state.connection_epoch
    epoch = ex._preempt_epoch
    origin = feet_pos(st)

    def steady(status):
        return ((state.world_scope(), state.connection_epoch) == scope and ex._preempt_epoch == epoch
                and _stance_safe(state, status) and feet_pos(status) == origin)

    def scene_at(opening=None):
        scan = scan_entities(ex, state, "hostile", radius=_SCAN)
        status = state.snapshot()
        if (not scan["ready"] or not steady(status)
                or (opening is None and not first_hunt_hint(state, status, requested, verify_fire_live=True))):
            return None
        return _choose(ex, state, status, scan["entities"], requested, opening=opening)

    scene = scene_at()
    if not scene or not steady(state.refresh_status(ex.client, max_age_s=0)):
        return False
    target_id = scene.target["id"]
    weapon = first_hunt_weapon(state)
    opened = None
    if scene.window:
        info = shelter_at_stance(state, state.snapshot())
        if info is None:
            return False
        # An interrupted dig may still remove the block; dispatch must be able to reclose it.
        opened = {**info, "hunt_window": (scene.window, scene.plug, scope[0])}
        state.set_sealed_shelter(opened)
        card_hit("C-1343", "原 C-1298：在已核验封口掩体开一格，保留脚格并隔开其他敌怪")
        result = ex.dig(scene.window, collect=False, retries=0, stop_on=("hurt", "death"))
        yield rec("dig", result, pos=scene.window)
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("开战窗口被安全层中断")
        fresh = scene_at(scene.window) if bare(observe_block(ex, scene.window, force=True).get("name")) in OPEN_AIR else None
        if not fresh or fresh.target["id"] != target_id:
            yield from reclose_hunt_window(ex, state, opened)
            raise Replan("开窗后未确认仍是同一只可安全攻击的敌怪")
    if not steady(state.refresh_status(ex.client, max_age_s=0)):
        raise Replan("固定站位交战前安全条件已变化")
    if opened is None:
        if is_underground(state, recorded_only=True):
            card_hit("C-1343", "原 C-1298：已知矿道单只近敌，原地迎击不追击")
        else:
            card_hit("C-1343", "原 C-1298：白天复核一只正在燃烧的僵尸，原地迎击")
    receipt = ex.attack(target_id, timeout_ms=4200, chase=False, weapon=weapon, stop_on=("hurt", "death"))
    yield rec("attack", receipt, entity=bare(scene.target["name"]))
    if opened:
        yield from reclose_hunt_window(ex, state, opened)
    return True
