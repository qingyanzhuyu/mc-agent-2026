"""Bounded, stationary first-kill opportunities in a mine or through a one-block slit."""
from dataclasses import dataclass
from functools import cache
from math import dist
from time import monotonic

from ..cardhit import card_hit
from ..runtime import Replan, is_night_shelter_window
from .base import rec
from .combat_materials import carried_sword
from .combat_scene import NIGHT_OPENING_MOBS, gate_reason
from .field import _ground_support, place_block, scan_entities
from .items import AXE_ORDER, OPEN_AIR, PLACEABLE_BLOCKS, SOLID_SUPPORT, bare, best_pickaxe
from .observations import observe_block
from .sightline import Cell, block_cell, can_reach_block, eye_pos, feet_pos, voxel_line_cells
from .surface_return import is_underground

_SCAN = 14
_REACH = 3.1
_TUNNEL_MOBS = NIGHT_OPENING_MOBS | {"husk", "drowned", "slime", "silverfish", "endermite"}
_FULL_BLOCKS = SOLID_SUPPORT | frozenset(PLACEABLE_BLOCKS)


@dataclass(frozen=True, slots=True)
class Sighting:
    target: dict
    window: Cell | None = None
    plug: str | None = None


def first_hunt_weapon(state):
    return carried_sword(state) or next((axe for axe in AXE_ORDER if state.count(axe)), None)


def _candidate_window(info, here):
    if not info or any(info.get(key) for key in ("opening", "pending_cut", "retreat", "hunt_window")):
        return None
    x, y, z = here
    plan = info.get("exit_plan") or {}
    plugs = plan.get("placed") or plan.get("seal_cells", ())
    return tuple(
        ((x + dx, y + 1, z + dz), dx, dz)
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
        if (x + dx, y + 1, z + dz) in plugs and (x + dx, y, z + dz) in plugs
    ) or None


def _stance_safe(state, st):
    intent = state.safety_intent
    soft_proximity = (isinstance(intent, dict) and intent.get("kind") == "flee"
                      and intent.get("severity") == "soft" and not intent.get("source")
                      and bare(intent.get("hostile")) == bare((st.get("nearest_hostile") or {}).get("name")))
    return (not gate_reason(state, st, min_health=12) and not state.get_in_wall()
            and not state.has_contact_fire(st) and not state.get_support().get("risk")
            and not state.get_recent_hurt(max_age_s=4) and (not intent or soft_proximity))


def first_hunt_hint(state, st, requested="any"):
    """Nominate using official status; require the full fresh scene before any action."""
    from .night_shelter import shelter_at_stance

    near = st.get("nearest_hostile") or {}
    name, distance = bare(near.get("name")), near.get("dist")
    if (type(distance) not in (int, float) or not 0 < distance <= _REACH + 0.4
            or name not in _TUNNEL_MOBS or requested not in ("any", name)
            or bare(st.get("dimension")) != "overworld" or not _stance_safe(state, st)
            or not first_hunt_weapon(state) or not st.get("pos")):
        return False
    if info := shelter_at_stance(state, st):
        return bool(is_night_shelter_window(st) and name in NIGHT_OPENING_MOBS
                    and _candidate_window(info, block_cell(st["pos"])))
    return is_underground(state, recorded_only=True)


def tunnel_hunt_seen(state, st):
    """Before soft proximity retreat, require a recent, untruncated singleton sighting."""
    scan = next((scan for scan in state.recent_entity_observations(after=monotonic() - 1.5)
                 if scan.types == {"hostile"}), None)
    if scan is None or len(scan.rows) != 1 or dist(scan.origin, st["pos"]) + 12 > scan.radius:
        return False
    mob = scan.rows[0]
    return mob["id"] == st["nearest_hostile"].get("id") and dist(mob["pos"], st["pos"]) < 3.2


def _rays(st, mob):
    # The server checks two rays to the entity's bounding box (§4.6).
    x, y, z = mob["pos"]
    height = 0.9 if bare(mob["name"]) == "spider" else 1.8
    eye = eye_pos(st)
    for fraction in (0.8, 0.5):
        aim = (x, y + fraction * height, z)
        yield dist(eye, aim), voxel_line_cells(eye, aim)[1:]


def _choose(ex, state, st, rows, requested, *, opening=None):
    from .night_shelter import shelter_at_stance

    pos = feet_pos(st)
    info = shelter_at_stance(state, st)
    here = block_cell(pos)
    if info is not None and not is_night_shelter_window(st):
        return None
    if not (0 < len(rows) < 40 and _ground_support(ex, st, force=True) is True):
        return None

    @cache
    def block(cell):
        return observe_block(ex, cell, force=True)

    def name(cell):
        return bare(block(cell).get("name"))

    if opening:
        windows = ((opening, 0, 0),)
    elif info is not None:
        windows = _candidate_window(info, here) or ()
    elif is_underground(state, recorded_only=True):
        windows = ((None, 0, 0),)
    else:
        return None
    for window, dx, dz in windows:
        plug = None
        if window is not None and not opening:
            x, y, z = window
            old = name(window)
            if (old not in PLACEABLE_BLOCKS or block(window).get("diggable") is False
                    or (old in SOLID_SUPPORT and old != "dirt" and not best_pickaxe(state))
                    or not all(name(cell) in _FULL_BLOCKS for cell in (
                        (x, y - 1, z), (x, y + 1, z), (x - dz, y, z + dx), (x + dz, y, z - dx),
                    )) or name((x + dx, y, z + dz)) not in OPEN_AIR
                    or not state.count(old)
                    or not can_reach_block(ex, st, window, read_block=block)):
                continue
            plug = old
        allowed = NIGHT_OPENING_MOBS if window else _TUNNEL_MOBS
        for target in rows:
            species = bare(target.get("name"))
            if (species not in allowed or requested not in ("any", species)
                    or dist(pos, target["pos"]) >= 3.2
                    or abs(target["pos"][1] - pos[1]) >= 1
                    or (target.get("health") is not None and target["health"] <= 0)):
                continue
            if not any(length <= _REACH and (window is None or window in ray)
                       and all(cell == window or name(cell) in OPEN_AIR for cell in ray)
                       for length, ray in _rays(st, target)):
                continue
            for other in rows:
                if other["id"] == target["id"]:
                    continue
                if window is None or not all(
                    any(cell != window and name(cell) in _FULL_BLOCKS for cell in ray)
                    for _, ray in _rays(st, other)
                ):
                    break
            else:
                return Sighting(target, window, plug)
    return None


def reclose_hunt_window(ex, state, info):
    """Normal completion or next shelter dispatch after preemption at an action boundary."""
    from .night_shelter import shelter_at_stance

    cell, item, world = info["hunt_window"]
    connection = state.connection_epoch

    def check(st):
        live = shelter_at_stance(state, st)
        if (state.world_scope() != world or state.connection_epoch != connection or live is None
                or live.get("hunt_window") != info["hunt_window"]
                or st.get("alive") is not True or not can_reach_block(ex, st, cell)):
            raise Replan("无法安全原地补封战斗窗口")

    def sealed(*_):
        live = state.get_sealed_shelter()
        if live is not None and live.pop("hunt_window", None) == info["hunt_window"]:
            state.set_sealed_shelter(live)

    st = state.refresh_status(ex.client, max_age_s=0)
    check(st)
    if bare(observe_block(ex, cell, force=True).get("name")) in _FULL_BLOCKS:
        sealed()
        return
    yield from place_block(ex, state, item, cell, check_status=check, on_confirmed=sealed)
    sealed()  # An already restored block does not invoke the placement callback.


def first_hunt(ex, state, requested):
    from .night_shelter import shelter_at_stance

    st = state.refresh_status(ex.client, max_age_s=0)
    if not first_hunt_hint(state, st, requested):
        return False
    rows = scan_entities(ex, state, "hostile", radius=_SCAN).get("entities", ())
    st = state.snapshot()
    if not first_hunt_hint(state, st, requested) or not (scene := _choose(ex, state, st, rows, requested)):
        return False
    origin = feet_pos(st)
    scope = state.world_scope(), state.connection_epoch
    target_id = scene.target["id"]
    weapon = first_hunt_weapon(state)
    st = state.refresh_status(ex.client, max_age_s=0)
    if (feet_pos(st) != origin or (state.world_scope(), state.connection_epoch) != scope
            or not first_hunt_hint(state, st, requested)):
        return False
    opened = None
    if scene.window:
        info = shelter_at_stance(state, st)
        if info is None:
            return False
        # Store before the action: even an interrupted dig may already have removed the plug.
        opened = {**info, "hunt_window": (scene.window, scene.plug, scope[0])}
        state.set_sealed_shelter(opened)
        card_hit("C-1298", "一格窗口只暴露一个可达目标，保留脚格封口")
        yield rec("dig", ex.dig(scene.window, collect=False, stop_on=["hurt", "death"]), pos=scene.window)
        rows = scan_entities(ex, state, "hostile", radius=_SCAN).get("entities", ())
        st = state.snapshot()
        if (bare(observe_block(ex, scene.window, force=True).get("name")) not in OPEN_AIR
                or not (fresh := _choose(ex, state, st, rows, requested, opening=scene.window))
                or fresh.target["id"] != target_id):
            raise Replan("开窗后未确认仍是同一只可安全攻击的敌怪")
    if (feet_pos(st) != origin or (state.world_scope(), state.connection_epoch) != scope
            or not _stance_safe(state, st)):
        raise Replan("固定站位交战前安全条件已变化")
    if opened is None:
        card_hit("C-1298", "已知矿道内只观察到单只近敌，原地迎击")
    receipt = ex.attack(target_id, timeout_ms=4200, chase=False, weapon=weapon, stop_on=["hurt", "death"])
    yield rec("attack", receipt, entity=bare(scene.target["name"]))
    if opened:
        yield from reclose_hunt_window(ex, state, opened)
    return True
