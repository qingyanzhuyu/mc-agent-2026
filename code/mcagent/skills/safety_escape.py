"""紧急安全脱险：上浮、灭火/脱岩浆、脱敌和方块窒息。"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Generator, Optional

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import STALLED_COUNTER_ESCAPE, Replan, State, effective_hostile_flee_dist, safety_proximity_hostile
from . import shallow_water
from .base import Param, Skill, failure, rec
from .items import SkillTerrain, bare, is_clear_space, is_safe_solid_floor
from .mining import WATER_BLOCKS, matches_fluid
from .nav_control import control_flee_burst, control_surface_jump
from .ocean_surface import SEA_SURFACE_Y, surface_wave_pos
from .registry import register
from .sightline import block_cell
from .terrain_scan import OCCLUDED, has_terrain_view, terrain_block
from .voxel_cache import get_block_snapshot
from .water_low_roof import repeated_shore_failure, shore_failure_site, try_low_roof_exit

if TYPE_CHECKING:
    from .stalled_defense import StalledDefense


BlockReader = Callable[[tuple[int, int, int]], Mapping[str, Any] | None]
_HEAD_WATER_BLOCKS = WATER_BLOCKS | {"kelp", "kelp_plant", "seagrass", "tall_seagrass"}
_OPEN_OCEAN_SURFACE_Y = 62.2
_CONTACT_HAZARDS = frozenset({
    "cactus", "sweet_berry_bush", "fire", "soul_fire", "lava", "flowing_lava",
    "magma_block", "campfire", "soul_campfire", "wither_rose", "powder_snow",
})
_HAZARD_EJECT_RADIUS = 3
_HAZARD_EJECT_MIN_DIST = 2.0
_HAZARD_EJECT_HOSTILE_DIST = 8.0


def _head_water_props(name: str) -> bool:
    # This is the legacy occupancy test, not a source/flowing water-level test.
    # Other named blocks can hold water only when their actual state says so.
    return name not in _HEAD_WATER_BLOCKS


def _read_head_cell(client: Any, cell: tuple[int, int, int]) -> dict:
    if not has_terrain_view(client):
        return get_block_snapshot(client, cell, force=True)
    return terrain_block(client, cell, reason="上浮前后头格水体复核", force=True,
                         need_props=_head_water_props, opaque=False)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _valid_pos(pos: Any) -> Optional[tuple[float, float, float]]:
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        return None
    if not all(_is_number(axis) for axis in pos):
        return None
    return (float(pos[0]), float(pos[1]), float(pos[2]))


def head_in_water(st: Mapping[str, Any], read_block: BlockReader | None) -> bool | None:
    """Read the §3.1 head cell; a missing §3.4 observation is not air."""
    if read_block is None or (pos := _valid_pos(st.get("pos"))) is None:
        return None
    x, y, z = pos
    try:
        block = read_block((math.floor(x), math.floor(y + 1.6), math.floor(z)))
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return None
    name = block.get("name") if isinstance(block, Mapping) else None
    if not isinstance(name, str) or bare(name).strip().lower() in ("", "unknown", OCCLUDED):
        return None
    return matches_fluid(block, _HEAD_WATER_BLOCKS)


def ocean_swell(st: Mapping[str, Any], read_block: BlockReader | None) -> bool:
    """Only observed air directly above the sea column can disarm a wave sample."""
    if read_block is None or (pos := surface_wave_pos(st, min_oxygen=10)) is None:
        return False
    x, _, z = block_cell(pos)
    try:
        for y in (SEA_SURFACE_Y, SEA_SURFACE_Y + 1):
            block = read_block((x, y, z))
            if not isinstance(block, Mapping) or bare(block.get("name")) not in ("air", "cave_air"):
                return False
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return False
    return True


def _open_air_above_head(st: Mapping[str, Any], read_block: BlockReader | None) -> bool:
    if read_block is None or (pos := _valid_pos(st.get("pos"))) is None:
        return False
    x, y, z = block_cell((pos[0], pos[1] + 1.6, pos[2]))
    try:
        for h in range(y, y + 3):
            block = read_block((x, h, z))
            if not isinstance(block, Mapping) or bare(block.get("name")) not in ("air", "cave_air"):
                return False
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return False
    return True


def surface_escape_required(
    st: Mapping[str, Any], read_block: BlockReader | None, *, state: State | None = None,
) -> bool:
    if state is not None and getattr(state, "_aquatic_swim", None) is not None:
        from .aquatic_swim import fishing_surface_override

        if (required := fishing_surface_override(state, st)) is not None:
            if not required and st.get("submerged"):
                card_hit("C-1252", "安全捞鱼短潜不触发普通沉水抢占")
            return required
    if st.get("submerged"):
        if state is None:
            return True
        from .escape import open_water_surface_cooling

        return not open_water_surface_cooling(state, st, read_block=read_block)
    oxygen = st.get("oxygen")
    return bool(st.get("in_water") and _is_number(oxygen) and oxygen <= 6 and head_in_water(st, read_block))


def _state_dict(state: Any) -> dict[str, Any]:
    if hasattr(state, "snapshot"):
        snap = state.snapshot()
        return dict(snap) if isinstance(snap, Mapping) else {}
    st = getattr(state, "st", None)
    return dict(st) if isinstance(st, Mapping) else {}



def _active_safety_kind(state: Any) -> str:
    raw = getattr(state, "safety_intent", None)
    if isinstance(raw, Mapping):
        expires_at = raw.get("expires_at")
        if _is_number(expires_at) and time.monotonic() >= expires_at:
            return ""
        raw = raw.get("kind") or raw.get("intent")
    return raw.strip().lower() if isinstance(raw, str) else ""


def _airborne(st: Mapping[str, Any]) -> bool:
    return st.get("on_ground") is False or st.get("in_air") is True


def _resolve_escape_hazard_step() -> Optional[Callable[..., Generator[dict, None, bool]]]:
    """懒加载 L2 脱险原语，避免未就绪或循环导入时阻塞模块加载。"""
    try:
        from .escape import escape_hazard_step
    except ImportError:
        return None
    return escape_hazard_step


def _observed_threat(ex: Any, hostile: Mapping) -> Optional[tuple[float, float, float]]:
    if (pos := _valid_pos(hostile.get("pos"))) is not None:
        return pos
    entity_id = hostile.get("id")
    observe = getattr(getattr(ex, "client", None), "get_entities", None)
    if entity_id is None or not callable(observe):
        return None
    try:
        entities = observe(radius=24, types=["hostile"]).get("entities") or ()
    except ApiError as err:
        if err.code not in ("not_loaded", "not_ready"):
            raise
        return None
    return next((_valid_pos(ent.get("pos")) for ent in entities if ent.get("id") == entity_id), None)


def _entity_hurt(hurt: Mapping[str, Any]) -> bool:
    if isinstance(hurt.get("source_entity"), Mapping):
        return True
    source = str(hurt.get("source") or "").strip().lower().removeprefix("minecraft:")
    return any(word in source for word in ("mob", "arrow", "projectile", "trident", "explosion", "fireball"))


def _hazard_cells(ex: Any, st: dict, *, feet_only: bool) -> list[tuple[int, int, int]]:
    pos = _valid_pos(st.get("pos"))
    if pos is None:
        return []
    x, y, z = block_cell(pos)
    cells = [(x, y, z)] if feet_only else [
        (x, y + dy, z + dz) for dx, dz in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)) for dy in (0, 1)
    ]
    terrain = SkillTerrain(ex, cells, fresh=True)
    return [cell for cell in cells if bare(terrain.name(cell)) in _CONTACT_HAZARDS]


def eject_from_contact_hazard(ex: Any, state: Any, st: dict | None = None, *,
                              feet_only: bool = False, force: bool = False) -> Generator[dict, None, bool]:
    """Step 2+ blocks off cactus/berry/fire before a non-combat skill continues.

    Only a real non-mob hurt (or ``force`` for a start-of-skill stance check) and no
    hostile within 8m qualify; otherwise the caller keeps its normal safety path.
    """
    st = st if isinstance(st, Mapping) else _state_dict(state)
    pos = _valid_pos(st.get("pos"))
    if (pos is None or st.get("ready") is False or st.get("alive") is False or st.get("on_ground") is not True
            or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))):
        return False
    hostile = safety_proximity_hostile(state, st, filter_neutral=False)
    dist = hostile.get("dist")
    if _is_number(dist) and dist <= _HAZARD_EJECT_HOSTILE_DIST:
        return False
    hazard = _hazard_cells(ex, st, feet_only=feet_only)
    if not hazard:
        return False
    if not force:
        hurt = state.get_recent_hurt(max_age_s=6.0)
        if not isinstance(hurt, Mapping) or _entity_hurt(hurt):
            return False
    x, y, z = block_cell(pos)
    candidates = [
        (x + dx, y + dy, z + dz)
        for dx in range(-_HAZARD_EJECT_RADIUS, _HAZARD_EJECT_RADIUS + 1)
        for dz in range(-_HAZARD_EJECT_RADIUS, _HAZARD_EJECT_RADIUS + 1)
        for dy in (0, -1, 1)
        if math.hypot(dx, dz) >= _HAZARD_EJECT_MIN_DIST
    ]
    terrain = SkillTerrain(ex, ((tx, ty + dy, tz) for tx, ty, tz in candidates for dy in (-1, 0, 1)), fresh=True)

    def name(cell):
        return bare(terrain.name(cell))

    safe = [
        cell for cell in candidates
        if name(cell) not in _CONTACT_HAZARDS
        and is_safe_solid_floor({"name": name((cell[0], cell[1] - 1, cell[2]))})
        and is_clear_space({"name": name(cell)}) and is_clear_space({"name": name((cell[0], cell[1] + 1, cell[2]))})
    ]
    safe.sort(key=lambda cell: (math.dist(pos, (cell[0] + 0.5, cell[1], cell[2] + 0.5)), cell[1] != y))
    for cell in safe[:3]:
        target = [cell[0] + 0.5, float(cell[1]), cell[2] + 0.5]
        try:
            result = ex.move_to(pos=target, rng=0, timeout=2.0, retries=0, stop_on=("death",))
        except (ApiError, Replan) as err:
            code, _ = failure(err)
            yield rec("move_to", pos=target, error_code=code, tactical="hazard_eject")
            continue
        yield rec("move_to", result, pos=target, tactical="hazard_eject")
        latest = state.refresh_status(ex.client, max_age_s=0) if hasattr(state, "refresh_status") else _state_dict(state)
        after = _valid_pos(latest.get("pos")) if isinstance(latest, Mapping) else None
        if after is None:
            return False
        here = block_cell(after)
        if (here not in hazard and math.hypot(after[0] - pos[0], after[2] - pos[2]) >= _HAZARD_EJECT_MIN_DIST
                and latest.get("on_ground") is not False):
            card_hit("C-1514", f"受伤来自接触性危险块 {bare(hazard[0]) if hazard else ''}，先移到两格外安全地面")
            return True
    return False


def _fallback_escape_step(ex: Any, state: Any, intent: str) -> Generator[dict, None, bool]:
    """Prefer guarded controls, then the bounded legacy pathfinder fallback."""

    if intent == "douse":
        if hasattr(state, "count") and state.count("water_bucket") >= 1 and hasattr(ex, "use_item"):
            yield rec("use_item", ex.use_item("water_bucket"), intent="douse")
            return True
        yield from control_surface_jump(ex, state)
        st = _state_dict(state)
        if not st.get("on_fire") and not st.get("in_lava"):
            return True
        find = getattr(getattr(ex, "client", None), "find_blocks", None)
        if st.get("alive") is not False and callable(find):
            for block in find(types=["water"], radius=8, limit=1).get("blocks") or ():
                if (water := _valid_pos(block.get("pos"))) is not None:
                    yield rec("move_to", ex.move_to(pos=list(water), rng=1, timeout=4.0, retries=0,
                                                  stop_on=("death",)), intent=intent)
                    return True
        return False

    if intent == "surface":
        st = _state_dict(state)
        shallow = shallow_water.shallow_attempt(ex, state, st) if isinstance(state, State) else None
        if shallow is not None:
            return bool((yield from shallow_water.recover_shallow_shore(ex, state, st, shallow, fallback=True)))
        if (yield from control_surface_jump(ex, state)):
            return True
        st = _state_dict(state)
        pos = _valid_pos(st.get("pos"))
        if pos and st.get("alive") is not False and (st.get("in_water") or st.get("submerged")):
            px, py, pz = pos
            yield rec("move_to", ex.move_to(pos=[px, py + 2.0, pz], rng=1, timeout=4.0, retries=0,
                                          stop_on=("death",)), intent=intent)
            state.refresh_status(ex.client, max_age_s=0)
            return True
        return False

    if intent == "flee":
        hostile = safety_proximity_hostile(state, _state_dict(state), filter_neutral=False)
        threat = _observed_threat(ex, hostile)
        if threat is None:
            return False
        is_creeper = str(hostile.get("name", "")).removeprefix("minecraft:").strip().lower() == "creeper"
        h_dist = hostile.get("dist")
        use_shield = (is_creeper and _is_number(h_dist) and h_dist <= 3.5
                      and hasattr(state, "count") and state.count("shield") >= 1 and hasattr(ex, "posture"))
        if not use_shield and (yield from control_flee_burst(ex, state, threat)):
            return True
        st = _state_dict(state)
        pos = _valid_pos(st.get("pos"))
        if pos is None or st.get("alive") is False:
            return False
        px, py, pz = pos
        dx, dz = px - threat[0], pz - threat[2]
        dist = math.hypot(dx, dz)
        if not dist:
            return False
        stride = 10.0 if is_creeper else 8.0
        shield_up = False
        try:
            if use_shield:
                ex.posture(shield=True)
                shield_up = True
            target = [px + dx * stride / dist, py, pz + dz * stride / dist]
            yield rec("move_to", ex.move_to(pos=target, rng=2, timeout=2.2, retries=0,
                                          stop_on=("death",)), intent=intent)
        finally:
            if shield_up and _state_dict(state).get("alive") is not False:
                try:
                    ex.posture(shield=False)
                except (ApiError, Replan):
                    pass
        return True

    yield rec("escape_noop", {"intent": intent, "fallback": True})
    return False


def _unstick_shallow_surface(ex, state, st):
    from . import nav_control
    from .escape import _exec_step, _find_step_cell, _water_escape_active, _water_place_reachable
    from .items import pick_placeable, total_placeable
    from .tunnel_seal import protected_tunnel_seal
    from .voxel_cache import voxel_cache_for
    from .world_memo import memo_for

    scope = state.world_scope(), state.connection_epoch, state.damage_epoch
    dim = scope[0][0]

    def swimming(status):
        return (_water_escape_active(status, dim) and status.get("in_water") and not status.get("submerged")
                and not status.get("in_vehicle") and not status.get("dimension_changing"))

    pos = _valid_pos(st.get("pos"))
    if pos is None or not swimming(st):
        return False
    if nav_control.available(ex):
        state.refresh_inventory(ex.client)
        if total_placeable(state):
            st = state.refresh_status(ex.client, max_age_s=0)
            pos = _valid_pos(st.get("pos"))
            if scope != (state.world_scope(), state.connection_epoch, state.damage_epoch):
                return False
            if pos is None or not swimming(st):
                return nav_control.on_dry_ground(ex, st)
            item = pick_placeable(state)
            cache = voxel_cache_for(state)
            cell = _find_step_cell(ex, state, st, cache, dim, set())
            memo = memo_for(state)
            seal = protected_tunnel_seal(state)
            if (cell is not None and cell[1] == math.floor(pos[1])
                    and not memo.is_blocked(cell, dimension=dim)
                    and not memo.is_near_void_edge(cell, dimension=dim, margin=3)
                    and (seal is None or cell not in seal.cells)
                    and _water_place_reachable(ex, st, pos, cell)):
                card_hit("C-1630", "浅水登岸寻路停滞，放实心垫脚后短控上岸")
                placed = yield from _exec_step(
                    "place", lambda: ex.place(item, pos=list(cell), retries=0, stop_on=("hurt", "death")),
                    on_ok=lambda: cache.invalidate(cell, dimension=dim), item=item, pos=list(cell),
                    reason="shallow_surface_unstick",
                )
                st = state.refresh_status(ex.client, max_age_s=0)
                if scope != (state.world_scope(), state.connection_epoch, state.damage_epoch):
                    return False
                if nav_control.on_dry_ground(ex, st):
                    return True
                if placed and swimming(st) and (current := _valid_pos(st.get("pos"))) is not None:
                    tread = (cell[0], cell[1] + 1, cell[2])
                    if nav_control.shallow_banks(ex, st, block_cell(current)).get(tread) == 1:
                        if (yield from nav_control.control_shallow_bank(ex, state, current, {tread: 1})):
                            return True
                    st = _state_dict(state)
    if scope == (state.world_scope(), state.connection_epoch, state.damage_epoch) and swimming(st):
        if (yield from try_low_roof_exit(ex, state, st)):
            card_hit("C-1630", "浅水登岸失败后就地清开低顶岸口，已确认登岸")
            return True
    return False


@register
class EmergencyEscape(Skill):
    name = "emergency_escape"
    description = "响应安全意图：上浮、灭火、避敌或反击、解除方块窒息"
    params = {
        "intent": Param(str, "紧急安全意图", default="surface", choices=("surface", "flee", "fight", "douse", "in_wall")),
    }
    goal = "safety:{intent}"
    cooldown_s = 1.0
    verified = "live"
    stalled_flee = False  # Internal dispatch flag, not a model or replay argument.
    counter_target: tuple[str, int] | None = None
    breakout_defense: tuple[str | None, float, float] | None = None
    finish_breakout_defense: Callable[[], None] | None = None
    _stalled_defense: StalledDefense | None = None
    _hostiles_cleared = False

    _start_pos: Optional[tuple[float, float, float]] = None
    _start_hostile_dist: Optional[float] = None
    _start_flee_clearance: float = 6.0
    _landing_recovery: bool = False
    _flee_step_ok: bool | None = None
    _read_landing_support: Callable[[Mapping[str, Any]], bool] | None = None
    _sealed_corridor: bool = False
    _cover_taken: bool = False
    _pit_exit_threat: Optional[int] = None
    _wall_cleared: bool = False
    _contact_fire: bool = False
    _read_surface_block: BlockReader | None = None
    _surface_started_wet: bool = False
    _surface_from_below: bool = False
    _cooling_resurface_stalled: bool = False
    _surface_boat_id: int | None = None
    _night_open_water: bool = False

    @property
    def defending_against_hostile(self) -> bool:
        return self.args["intent"] == "fight" or self.stalled_flee or self._stalled_defense is not None

    def _defend_stall(self, ex, state):
        from .stalled_defense import StalledDefense

        self._stalled_defense = StalledDefense(self.counter_target, breakout=self.breakout_defense)
        defense = yield from self._stalled_defense.run(ex, state)
        if self.counter_target is not None:
            from ..loop.flee_retry import clear_stalled_counter

            clear_stalled_counter(state, self.counter_target)
        if defense is None:
            return False
        self._cover_taken = defense == "pillar"
        self._sealed_corridor = defense == "sealed"
        self._hostiles_cleared = defense in ("fought", "clear")
        if defense == "hold":
            raise Replan("近战怪仍在，原地等待有效射界或安全封口")
        if self.counter_target is None:
            card_hit("C-970", "已垫高、封道或完成有界反击，按自保证据验收而非水平撤退位移")
        return True

    def _defend_after_retreat_stall(self, ex, state, scope):
        from ..loop.flee_retry import close_melee_stall, flee_retry_scope
        from .combat_eval import best_melee_weapon
        from .items import best_pickaxe, total_placeable

        if (self._stalled_defense is not None or self._landing_recovery
                or not callable(getattr(ex.client, "get_entities", None))
                or not close_melee_stall(state, state.st, self._start_pos, client=ex.client)):
            return False
        st = state.refresh_status(ex.client, max_age_s=0)
        if (flee_retry_scope(state) != scope
                or not close_melee_stall(state, st, self._start_pos, client=ex.client)
                or not (state.inventory_dirty or total_placeable(state)
                        or (not state.in_safe_mode and (best_melee_weapon(state, st) or best_pickaxe(state))))):
            return False
        card_hit("C-1230", "实测贴身撤退停滞，本次派发内原地反击或取掩护")
        return (yield from self._defend_stall(ex, state))

    @property
    def stalled_flee_acted(self) -> bool:
        return self._stalled_defense is not None and self._stalled_defense.acted

    @property
    def stalled_flee_progress_pending(self) -> bool:
        defense = self._stalled_defense
        return defense is not None and (defense.killed or (
            self.counter_target is not None and self._hostiles_cleared and defense.struck
        ))

    @staticmethod
    def _has_active_hazard(state: Any, st: dict[str, Any], *, include_precautionary: bool = True) -> bool:
        if callable(get_in_wall := getattr(state, "get_in_wall", None)) and get_in_wall() is not None:
            return True
        if isinstance(state, State) and state.has_contact_fire():
            return True
        kind = _active_safety_kind(state)
        if kind and kind != "surface":
            intent = state.safety_intent
            if kind not in ("eat", "heal") or (isinstance(intent, Mapping) and intent.get("severity") == "urgent"):
                return True
        if ((st.get("in_water") and (include_precautionary or kind == "surface"))
                or st.get("submerged") or st.get("in_lava") or st.get("on_fire")):
            return True
        if include_precautionary:
            hostile = safety_proximity_hostile(state, st, filter_neutral=False)
            if _is_number(dist := hostile.get("dist")) and dist <= 12.0:
                return True
        if kind == "surface" or any(
            _is_number(val := st.get(key)) and val < 20.0 for key in ("oxygen", "air", "breath")
        ):
            card_hit("C-367", "干地的旧氧量或上浮意图不再单独开放应急脱险")
        return False

    @classmethod
    def blocked(cls, state) -> str:
        st = _state_dict(state)
        return "" if _airborne(st) or cls._has_active_hazard(state, st) else "当前无紧急安全风险"

    def can_start(self, state) -> bool:
        intent = self.args["intent"]
        if intent == "in_wall":
            return state.get_in_wall() is not None
        st = _state_dict(state)
        if intent == "surface":
            if st.get("in_water") or st.get("submerged"):
                return not (isinstance(state, State) and shallow_water.shallow_recheck_pending(state, st))
            if self._has_active_hazard(state, st):
                card_hit("C-887", "干地上的其他险情不再放行上浮意图")
            return False
        if intent == "fight":
            from .combat_eval import equipped_counter_sword

            return (_is_number(hp := st.get("health")) and hp >= 10 and bool(equipped_counter_sword(state, st))
                    and self._has_active_hazard(state, st) and bool(safety_proximity_hostile(state, st)))
        if intent == "flee":
            active = self._has_active_hazard(state, st)
            if _airborne(st) or _active_safety_kind(state) == "void_risk":
                if not active:
                    card_hit("C-887", "无近敌但已离地，允许逃生技能尝试安全落地")
                return True
            if active and not safety_proximity_hostile(state, st, filter_neutral=False):
                card_hit("C-887", "无敌怪或落地风险，拒绝其他险情触发逃敌")
                return False
            return active
        return self._has_active_hazard(state, st)

    def run(self, ex, state):
        intent = self.args["intent"]
        flee_scope = None
        if intent == "flee" and isinstance(state, State):
            from ..loop.flee_retry import flee_retry_scope

            flee_scope = flee_retry_scope(state)
        if intent == "surface":
            self._read_surface_block = partial(_read_head_cell, ex.client)
        setter = getattr(state, "set_active_escape", None)
        if callable(setter):
            setter(STALLED_COUNTER_ESCAPE if self.counter_target is not None and intent == "fight" else intent)
        try:
            escape_step = _resolve_escape_hazard_step()
            if intent == "in_wall":
                # No generic pathfinder fallback: only the local proof can release the latch.
                self._wall_cleared = bool(escape_step and (yield from escape_step(ex, state, intent)))
                if not self._wall_cleared:
                    raise Replan("窒息未解除：无已验证安全退路，或净空/伤害后验未通过")
                return True
            if intent == "fight" and self.counter_target is not None:
                if (yield from self._defend_stall(ex, state)):
                    return True
                raise Replan("反击条件已改变，重新评估掩护或撤退")
            st = _state_dict(state)
            self._start_pos = _valid_pos(st.get("pos"))
            if intent == "surface":
                from ..loop.context import is_daytime
                from .escape import open_water_surface_cooling

                night_surface = is_daytime(state) is False
                self._surface_started_wet = bool(st.get("in_water") or st.get("submerged"))
                shore_site = shore_failure_site(state, st) if isinstance(state, State) else None
                self._surface_from_below = bool(st.get("submerged") or (
                    st.get("in_water") and head_in_water(st, self._read_surface_block) is True
                ))
                if (st.get("submerged") and state.get_in_wall() is None
                        and open_water_surface_cooling(state, st, read_block=self._read_surface_block)):
                    self._surface_from_below = False  # A wave is not a rescue; this attempt needs a dry landing.
                self._night_open_water = False
                shallow = shallow_water.shallow_attempt(ex, state, st) if isinstance(state, State) else None
            hostile = safety_proximity_hostile(state, st, filter_neutral=False) if intent in ("flee", "fight") else None
            dist = hostile.get("dist") if isinstance(hostile, Mapping) else None
            self._start_hostile_dist = dist if _is_number(dist) else None
            if intent in ("flee", "fight"):
                from .escape import flee_progress_start_dist

                # Capture why we started before /status refresh can replace the airborne sample.
                self._landing_recovery = intent == "flee" and not hostile and (
                    _airborne(st) or _active_safety_kind(state) == "void_risk"
                )

                name = bare(hostile.get("name")).strip().lower() if isinstance(hostile, Mapping) else ""
                self._start_flee_clearance = flee_progress_start_dist(state, name)
            self._sealed_corridor = False
            self._cover_taken = False
            self._hostiles_cleared = False
            self._pit_exit_threat = None
            self._contact_fire = (
                intent == "douse" and isinstance(state, State) and state.has_contact_fire(st) and not st.get("in_lava")
            )
            if intent == "flee" and self.stalled_flee:
                from ..loop.flee_retry import consume_close_flee_stalls

                consume_close_flee_stalls(state)
                if self.counter_target is not None and callable(setter):
                    setter(STALLED_COUNTER_ESCAPE)
                try:
                    defended = yield from self._defend_stall(ex, state)
                finally:
                    if self.finish_breakout_defense is not None:
                        self.finish_breakout_defense()
                if self.breakout_defense is not None:
                    if not defended:
                        card_hit("C-1353", "L5 未确认封口或击杀，结束本次防守并冷却")
                        raise Replan("破局 L5 无法核验原地防守，不重发寻路")
                    card_hit("C-1353", "L5 确认封口或击杀，解除撤退锁定")
                if defended:
                    return True
                if self.counter_target is not None and callable(setter):
                    setter(intent)
            cooling_resurfaces = 0
            local_shore = None
            if intent == "surface" and shallow is not None and escape_step is not None:
                local_shore = yield from shallow_water.recover_shallow_shore(ex, state, st, shallow)
            if local_shore:
                ok = local_shore
            elif escape_step is not None:
                if intent == "surface":
                    gen = escape_step(ex, state, intent, night_surface=night_surface)
                else:
                    gen = (escape_step(ex, state, intent, landing_recovery=True) if self._landing_recovery
                           else escape_step(ex, state, intent))
                sealed_places = 0
                held_seal = False
                cover_ok = False
                pit_exit = None
                ok = False
                try:
                    while True:
                        try:
                            step = next(gen)
                        except StopIteration as stop:
                            ok = stop.value
                            break
                        if isinstance(step, Mapping) and step.get("night_open_water"):
                            self._night_open_water = True
                            if self._surface_from_below:
                                card_hit("C-733", "夜间开阔水面露头后同次派发继续游，不能以换气代替登岸")
                        if isinstance(step, Mapping) and step.get("op") == "cooling_resurface":
                            cooling_resurfaces = step["count"]
                        if isinstance(step, Mapping) and not step.get("error_code"):
                            if step.get("tunnel_seal"):
                                sealed_places += 1
                            if step.get("op") == "hold_tunnel_seal":
                                held_seal = True
                            if (step.get("op") in ("hold_ranged_cover", "hold_escape_refuge")
                                    or (step.get("skeleton_cover") and not step.get("ranged_hold"))):
                                cover_ok = True
                            if step.get("op") == "counterattack_cleared":
                                self._hostiles_cleared = True
                            if step.get("op") == "ranged_pit_exit":
                                pit_exit = step.get("threat_id")
                            if intent == "surface" and step.get("op") == "interact":
                                self._surface_boat_id = step.get("surface_boat")
                        yield step
                finally:
                    close = getattr(gen, "close", None)
                    if callable(close):
                        close()
                self._sealed_corridor = bool(ok and (sealed_places >= 2 or held_seal))
                self._pit_exit_threat = pit_exit if ok else None
                self._cover_taken = bool(ok and cover_ok and pit_exit is None)
                self._cooling_resurface_stalled = cooling_resurfaces >= 2 and not ok
                if intent == "douse" and not ok and (
                    self._contact_fire or (isinstance(state, State) and state.has_contact_fire())
                ):
                    raise Replan("接触火焰脱险未完成：尚未确认离开火格")
            else:
                if self._contact_fire:
                    raise Replan("接触火焰脱险未完成：安全短控不可用")
                ok = yield from _fallback_escape_step(ex, state, intent)
                if intent == "douse" and ok and isinstance(state, State):
                    state.refresh_status(ex.client, max_age_s=0)
            if intent == "surface":
                st = _state_dict(state)
                shallow_unstick = (not ok and isinstance(state, State)
                                   and st.get("in_water") and not st.get("submerged"))
                if shallow_unstick:
                    ok = yield from _unstick_shallow_surface(ex, state, st)
                    st = _state_dict(state)
                    if ok:
                        local_shore = None
                        self._cooling_resurface_stalled = False
                # Covered-air and horizontal recovery are explicit L2 successes.
                # A first cooldown resurface only restores air; a fallback jump proves no landing.
                if (night_surface and self._surface_from_below and not self._night_open_water
                        and (st.get("in_water") is not False or st.get("on_ground") is not True)
                        and (cooling_resurfaces == 1 or (
                            (not ok or escape_step is None) and (
                                open_water_surface_cooling(state, st)
                                or _open_air_above_head(st, self._read_surface_block)
                            )
                        ))):
                    self._night_open_water = True
                    card_hit("C-1033", "夜间开阔水面只恢复呼吸，未证实登岸或水平脱险")
                if not ok:
                    self._surface_boat_id = None
                reason = self.verify_done(state)
                if local_shore is False and not reason:
                    reason = "登岸未完成：未确认干地落脚"
                if isinstance(state, State) and repeated_shore_failure(
                    state, shore_site, st,
                    failed=bool(reason and (self._night_open_water or not self._surface_from_below)),
                ) and not shallow_unstick and (yield from try_low_roof_exit(ex, state, st)):
                    st = _state_dict(state)
                    self._cooling_resurface_stalled = False
                    ok = True
                    reason = self.verify_done(state)
                if shallow is not None:
                    shallow_water.note_shallow_outcome(state, st, shallow, failed=bool(reason))
                if reason:
                    if self._cooling_resurface_stalled:
                        card_hit("C-913", "冷却期再次露头但未脱离原位，不记为上浮完成")
                    raise Replan(reason)
                if self._night_open_water and not ok:
                    raise Replan("登岸未完成：未确认干地支撑")
                # C-515 can complete surfacing while the bot is still swimming.
                if isinstance(state, State) and st.get("in_water") is False and st.get("on_ground") is True:
                    from .escape import clear_pending_water_steps

                    clear_pending_water_steps(state)
                return True
            if intent == "douse":
                reason = self.verify_done(state)
                if not reason and escape_step is not None and isinstance(state, State) and not ok:
                    reason = "灭火/脱岩浆未完成：未在同一会话确认脱险"
                if reason:
                    card_hit("C-727", "灭火未通过后验，受控重规划而非技能违约")
                    raise Replan(reason)
            if intent in ("flee", "fight"):
                self._flee_step_ok = bool(ok)
                self._read_landing_support = None
                if self._landing_recovery and not ok:
                    from .escape import has_landing_support

                    self._read_landing_support = partial(has_landing_support, ex.client)
                # Skill.step() treats any generator return as success. Fail here so
                # the loop keeps the hazard active and can dispatch its scout fallback.
                if reason := self.verify_done(state):
                    if flee_scope is not None:
                        from ..loop.flee_retry import close_flee_failure_reason

                        # Preserve the existing quick defense after an actual short retreat or
                        # at critical HP. Stationary replans get the same-target dispatch budget.
                        if (close_flee_failure_reason(reason)
                                and (state.hp <= state.config.hp_crit or self._start_pos != _valid_pos(state.st.get("pos")))
                                and (yield from self._defend_after_retreat_stall(ex, state, flee_scope))
                        ):
                            return True
                    raise Replan(reason)
                return True
            return ok
        except (ApiError, Replan) as err:
            if intent == "surface" and "实心顶板下无已验证脱险路径" in str(err):
                from .escape import surface_roof_last_resort

                card_hit("C-1514", "上浮无已验证路线，改挖头顶一格或横游最近露天水面")
                if (yield from surface_roof_last_resort(ex, state)):
                    return True
            if flee_scope is not None:
                from ..loop.flee_retry import CLOSE_FLEE_MOVE_FAILURES
                from .escape import _is_preemption

                if failure(err)[0] in CLOSE_FLEE_MOVE_FAILURES and not _is_preemption(err) and (
                    yield from self._defend_after_retreat_stall(ex, state, flee_scope)
                ):
                    return True
            raise
        finally:
            if callable(setter):
                setter(None)

    def verify_done(self, state, before_counts=None) -> str:
        st = _state_dict(state)
        intent = self.args["intent"]
        if intent == "in_wall":
            return "" if self._wall_cleared and state.get_in_wall() is None else "窒息未解除：尚未确认净空且无新受伤"

        if intent == "surface":
            if not self._surface_started_wet:
                card_hit("C-887", "上浮起步时身体和头部均未在水中，拒绝干地假完成")
                return "上浮未完成：起始未在水中"
            vehicle = st.get("in_vehicle")
            if (self._surface_boat_id is not None and isinstance(vehicle, Mapping)
                    and vehicle.get("id") == self._surface_boat_id and st.get("submerged") is False):
                return ""  # Verified aboard; do not require or report a dry landing.
            if self._cooling_resurface_stalled:
                return "上浮未完成：冷却期反复上浮，未确认登岸或水平移离后仍能呼吸"
            if self._night_open_water or not self._surface_from_below:
                if st.get("in_water") is True:
                    card_hit("C-445", "浮水登岸结束时身体仍在水中，不记为完成")
                    return "登岸未完成：仍处于水中"
                if st.get("in_water") is not False or st.get("on_ground") is not True:
                    return "登岸未完成：未确认干地落脚"
            unfinished = "上浮未完成：未确认头部离水"
            if st.get("submerged"):
                return unfinished
            read_block = self._read_surface_block
            wet_head = head_in_water(st, read_block)
            if wet_head is True:
                return unfinished
            if st.get("in_water") is False:
                return ""
            if wet_head is False or (
                read_block is not None
                and (pos := _valid_pos(st.get("pos"))) is not None
                and pos[1] >= _OPEN_OCEAN_SURFACE_Y
            ):
                oxygen = st.get("oxygen")
                if not _is_number(oxygen) or oxygen < 15:
                    card_hit("C-367", "由头格或海面高度确认浮出水面，不等待冻结的氧气读数")
                return ""
            return unfinished

        if intent == "douse":
            if isinstance(state, State) and state.has_contact_fire(st):
                return "接触火焰脱险未完成：仍处于火格或有未核对的火伤"
            if self._contact_fire and not st.get("in_lava"):
                return ""
            if not st.get("on_fire") and not st.get("in_lava"):
                return ""
            return "灭火/脱岩浆未完成：仍处于着火或岩浆中"

        if intent in ("flee", "fight"):
            step_error = "脱离未完成：未找到可确认的安全退路" if self._flee_step_ok is False else ""
            if self._sealed_corridor or self._cover_taken or self._hostiles_cleared:
                return ""
            hostile = safety_proximity_hostile(state, st, filter_neutral=False)
            if not hostile:
                if self._start_hostile_dist is None:
                    from .escape import FLEE_RELOCATE_MIN_HORIZONTAL, is_dry_landing

                    start = self._start_pos
                    pos = _valid_pos(st.get("pos"))
                    short = start is not None and (
                        pos is None or math.hypot(pos[0] - start[0], pos[2] - start[2]) < FLEE_RELOCATE_MIN_HORIZONTAL
                    )
                    if self._landing_recovery:
                        read = self._read_landing_support
                        if not is_dry_landing(st) or not (self._flee_step_ok or (read and read(st))):
                            return "脱离未完成：尚未确认安全落地"
                        if short or not self._flee_step_ok:
                            card_hit("C-723", "坠落按安全落地证据验收，不再强求外迁")
                        return ""
                    if short:
                        card_hit("C-630", "无敌怪起步的逃生未达到外迁位移，不记为完成")
                        return "脱离未完成：无敌对生物时水平位移不足 2 格"
                return step_error
            if hostile is not st.get("nearest_hostile"):
                st["nearest_hostile"] = hostile
            from .escape import (
                FLEE_MIN_HORIZONTAL_PROGRESS, _RANGED_HOSTILES, creeper_flee_clearance,
                flee_stalled_from_range, short_range_flee_confirmed,
            )

            h_name = str(hostile.get("name", "")).removeprefix("minecraft:").strip().lower()
            is_creeper = h_name == "creeper"
            is_ranged = h_name in _RANGED_HOSTILES
            if is_creeper:
                safe_dist = creeper_flee_clearance(state)
            else:
                safe_dist = effective_hostile_flee_dist(state, h_name)
            dist = hostile.get("dist")
            cur_pos = _valid_pos(st.get("pos"))
            start = self._start_pos
            stalled = start is not None and cur_pos is not None and math.hypot(
                cur_pos[0] - start[0], cur_pos[2] - start[2],
            ) < FLEE_MIN_HORIZONTAL_PROGRESS
            if stalled and (not _is_number(dist) or dist < safe_dist):
                if is_creeper and _is_number(dist) and dist >= 7.0:
                    card_hit("C-294", "苦力怕仍在旧 7m 验收范围外、但未达到新安全距")
                card_hit("C-294", "未封道或进掩体，水平停滞且敌怪仍触发逃生")
                return "脱离未完成：敌对生物仍处于近战威胁距离，水平位移不足 0.35m"
            # Crossing the policy threshold is progress even if the last step was short.
            if (is_ranged and _is_number(dist) and dist >= safe_dist
                    and self._start_hostile_dist is not None and self._start_hostile_dist < safe_dist):
                return step_error
            if flee_stalled_from_range(start, self._start_hostile_dist, st, start_clearance=self._start_flee_clearance):
                card_hit("C-312", "逃生验收拒绝仅靠起跑时已满足的距离，交回主循环失败处理")
                return "脱离未完成：远距撤退未产生 1.5m 水平位移，也未拉开 2m 敌距"
            if _is_number(dist) and dist >= safe_dist:
                return step_error
            if (
                self._pit_exit_threat is not None and hostile.get("id") == self._pit_exit_threat
                and _is_number(dist) and dist >= 4.5
            ):
                return step_error
            if is_ranged:
                # A real burst from point-blank range can buy room without clearing the full radius.
                # This exception cannot validate repeated sidesteps that start outside melee range.
                if (self._start_hostile_dist is not None and self._start_hostile_dist < self._start_flee_clearance
                        and _is_number(dist) and dist >= max(self._start_flee_clearance, self._start_hostile_dist + 2.0)
                        and start is not None and cur_pos is not None
                        and math.hypot(cur_pos[0] - start[0], cur_pos[2] - start[2]) >= 4.0):
                    return step_error
                if _is_number(dist) and dist >= 6.0:
                    card_hit("C-774", "仍在远程敌怪的实际逃生半径内，拒绝按旧 6 格距离验收")
                return step_error or "脱离未完成：远程敌怪仍在有效逃生距离内"
            if (
                not is_creeper and _is_number(dist) and dist >= self._start_flee_clearance
                and self._start_hostile_dist is not None and self._start_hostile_dist >= self._start_flee_clearance
            ):
                # A sidestep that starts and ends at range is not a close-range burst.
                card_hit("C-834", "近战撤退仍未达到扩大的逃生距离，拒绝按旧 6 格验收")
                return "脱离未完成：敌对生物仍处于近战威胁距离"
            if start is not None and cur_pos is not None:
                if math.dist(start, cur_pos) >= 4.0:
                    return step_error
                if short_range_flee_confirmed(start, self._start_hostile_dist, st, min_moved=1.5):
                    return step_error
            if is_creeper and _is_number(dist) and dist >= 7.0:
                card_hit("C-294", "苦力怕仍在旧 7m 验收范围外、但未达到新安全距")
            return "脱离未完成：敌对生物仍处于近战威胁距离"

        return ""
