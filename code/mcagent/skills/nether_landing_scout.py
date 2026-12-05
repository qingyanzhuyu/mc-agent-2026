"""Read the Nether landing without moving; reuse the survey for expedition supplies."""
from __future__ import annotations

import time
from math import atan2, degrees, dist
from typing import Any, Mapping, Optional, Sequence

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import rec
from .items import AIR, PASSABLE_COVER, bare
from .nether_site import PORTAL, _cell, _dimension, _hazard, _pos
from .world_memo import memo_for

SCOUT_RADIUS = 24
SCOUT_ENTITY_RADIUS = 32
SCOUT_BUDGET_S = 4.0
# 同一扇门 10 分钟内重复进出门时不重读，避免把摸门那几秒拖长。
SURVEY_FRESH_S = 600.0
NEAR_HAZARD_M = 8.0
CLOSE_THREAT_M = 3.0

_LAVA = ("lava",)
_FIRE = ("fire", "soul_fire")
_MAGMA = ("magma_block",)
_SOUL = ("soul_sand", "soul_soil")
_FORTRESS = ("nether_bricks", "nether_brick_fence")
_BASTION = ("polished_blackstone_bricks", "gilded_blackstone", "gold_block")
_GOLD_ORE = ("nether_gold_ore",)
_GLOWSTONE = ("glowstone",)
_TERRAIN = ("netherrack", "basalt", "blackstone", "nether_quartz_ore", "soul_sand", "soul_soil")
_GROUPS = (
    ("lava", _LAVA), ("fire", _FIRE), ("magma", _MAGMA), ("soul", _SOUL),
    ("fortress", _FORTRESS), ("bastion", _BASTION), ("gold_ore", _GOLD_ORE),
    ("glowstone", _GLOWSTONE),
)
_SCAN_TYPES = tuple(sorted({*_LAVA, *_FIRE, *_MAGMA, *_SOUL, *_FORTRESS, *_BASTION,
                            *_GOLD_ORE, *_GLOWSTONE, *_TERRAIN, PORTAL}))
_THREATS = ("ghast", "hoglin", "blaze", "magma_cube", "wither_skeleton")
_ENTITY_TYPES = (*_THREATS, "piglin", "zombified_piglin")
_NON_SOLID = AIR | PASSABLE_COVER | frozenset({
    "lava", "water", "bubble_column", PORTAL, "fire", "soul_fire",
})
_COMPASS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")


def _num(value: Any, default: float = 0.0) -> float:
    return float(value) if type(value) in (int, float) else default


def _name_of(row: Any) -> str:
    return bare(row.get("name")).strip().lower() if isinstance(row, Mapping) else ""


def _cell_of(row: Any) -> Optional[list[int]]:
    pos = row.get("pos") if isinstance(row, Mapping) else None
    if isinstance(pos, (list, tuple)) and len(pos) == 3 and all(type(v) in (int, float) for v in pos):
        return [int(v // 1) for v in pos]
    return None


def _xz(a: Sequence[float], b: Sequence[float]) -> float:
    return dist((a[0], a[2]), (b[0], b[2]))


def direction_of(origin: Sequence[float], target: Sequence[float]) -> str:
    """MC 坐标里 +Z 是南、+X 是东；返回八向罗盘名。"""
    dx, dz = target[0] - origin[0], target[2] - origin[2]
    if dx == 0 and dz == 0:
        return ""
    return _COMPASS[int(round(degrees(atan2(dx, -dz)) / 45.0)) % 8]


def _solid(rows: Mapping[Any, Mapping[str, Any]], cell: Sequence[int]) -> bool:
    block = rows.get(tuple(cell))
    if not isinstance(block, Mapping):
        return False
    name = _name_of(block)
    return bool(name) and name not in _NON_SOLID


def _blocks_at(ex, cells: Sequence[Sequence[int]]) -> Mapping[Any, Mapping[str, Any]]:
    """批量读块；离线夹具没有 get_blocks_batch 时退回逐格读。"""
    client = ex.client
    reader = getattr(client, "get_blocks_batch", None)
    if callable(reader):
        try:
            return reader(list(cells)) or {}
        except (ApiError, TimeoutError):
            return {}
    single = getattr(client, "get_block", None)
    if not callable(single):
        return {}
    out: dict[Any, Mapping[str, Any]] = {}
    for cell in cells:
        try:
            block = single(pos=list(cell))
        except (ApiError, Replan, TimeoutError, TypeError, ValueError):
            continue
        if isinstance(block, Mapping):
            out[tuple(cell)] = block
    return out


def _support_readings(ex, foot: Sequence[int]) -> dict[str, Any]:
    """脚下承重、四周 3 格实心数与往下多深才见实地。"""
    x, y, z = foot
    below = [(x, y - depth, z) for depth in range(1, 9)]
    around = [(x + dx * step, y - 1, z + dz * step)
              for step in (1, 3) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    rows = _blocks_at(ex, [*below, *around])
    foot_solid = _solid(rows, below[0])
    drop, bottom = 8, None
    for depth in range(1, 9):
        if _solid(rows, below[depth - 1]):
            drop, bottom = depth - 1, list(below[depth - 1])
            break
    return {
        "foot_solid": foot_solid,
        "solid_around": sum(1 for cell in around if _solid(rows, cell)),
        "drop": 0 if foot_solid else max(1, drop),
        "bottom": bottom,
    }


def _entity_rows(ex) -> list[dict[str, Any]]:
    try:
        found = ex.client.get_entities(radius=SCOUT_ENTITY_RADIUS, types=list(_ENTITY_TYPES)) or {}
    except (ApiError, TimeoutError):
        return []
    rows = found.get("entities") if isinstance(found, Mapping) else None
    return [row for row in (rows or ()) if isinstance(row, Mapping) and _name_of(row)]


def _interrupt(ex, state, health0: float, entities: Sequence[Mapping[str, Any]]) -> str:
    """掉血、着火或怪贴到 ≤3 格：返回原因，调用方立刻回门。"""
    try:
        st = state.refresh_status(ex.client, max_age_s=0)
    except (ApiError, TimeoutError):
        return ""
    if st.get("alive") is False:
        return "death"
    if _dimension(st) != "nether":
        return "dimension_changed"
    if _hazard(st):
        return "fire" if st.get("on_fire") or st.get("in_lava") else "hazard"
    if _num(st.get("health"), 20.0) < health0 - 0.01:
        return "hurt"
    close = [(_name_of(row), _num(row.get("dist"), 99.0)) for row in entities
             if _name_of(row) in _ENTITY_TYPES]
    threat = st.get("nearest_hostile")
    if isinstance(threat, Mapping) and _name_of(threat) in _ENTITY_TYPES:
        close.append((_name_of(threat), _num(threat.get("dist"), 99.0)))
    nearest = min((row for row in close if row[1] <= CLOSE_THREAT_M), key=lambda row: row[1], default=None)
    return f"hostile_close:{nearest[0]}@{nearest[1]:.0f}" if nearest else ""


def scout_nether_landing(
    ex, state, *, source_portal: Any = None, budget_s: float = SCOUT_BUDGET_S,
) -> Optional[dict[str, Any]]:
    """读一次下界落点：方块、承重、落差、生物、群系。只读，不 yield 动作。"""
    started = time.monotonic()

    def left() -> float:
        return budget_s - (time.monotonic() - started)

    try:
        status = state.refresh_status(ex.client, max_age_s=0)
    except (ApiError, TimeoutError):
        return None
    if status.get("ready") is not True or _dimension(status) != "nether":
        return None
    try:
        foot = _cell(_pos(status))
    except Replan:
        return None
    health = _num(status.get("health"), 20.0)
    survey: dict[str, Any] = {
        "dimension": "the_nether", "read_at": time.time(), "read_s": 0.0,
        "portal": None, "source_portal": None, "biome": bare(status.get("biome")).strip().lower(),
        "blocks": {}, "counts": {}, "entities": {}, "entity_nearest": {},
        "hazards": {}, "support": {"foot_solid": False, "solid_around": 0, "drop": 8, "bottom": None},
        "open": False, "safe": False, "complete": False, "interrupted": "",
        "fortress": None, "bastion": None, "health": health,
    }
    if isinstance(source_portal, (list, tuple)) and len(source_portal) == 3:
        survey["source_portal"] = [int(v // 1) for v in source_portal]

    rows: list[dict[str, Any]] = []
    if left() > 0.5:
        try:
            found = ex.client.find_blocks(types=list(_SCAN_TYPES), radius=SCOUT_RADIUS, limit=96) or {}
        except (ApiError, TimeoutError):
            found = {}
        rows = [row for row in (found.get("blocks") if isinstance(found, Mapping) else None) or ()
                if isinstance(row, Mapping) and _name_of(row)]
    for category, names in _GROUPS:
        hits = [row for row in rows if _name_of(row) in names]
        survey["counts"][category] = len(hits)
        if hits:
            nearest = min(hits, key=lambda row: _num(row.get("dist"), 99.0))
            survey["blocks"][category] = {
                "name": _name_of(nearest), "pos": _cell_of(nearest),
                "dist": round(_num(nearest.get("dist"), 99.0), 1),
            }
    for category in ("lava", "fire", "magma"):
        entry = survey["blocks"].get(category)
        if entry and entry.get("dist") is not None:
            survey["hazards"][category] = entry["dist"]
    for category in ("fortress", "bastion"):
        entry = survey["blocks"].get(category)
        if entry and entry.get("pos"):
            survey[category] = {**entry, "dir": direction_of(foot, entry["pos"])}
    gate = next((row for row in rows if _name_of(row) == PORTAL), None)
    if gate is not None:
        survey["portal"] = _cell_of(gate)

    interrupted = _interrupt(ex, state, health, ())
    if interrupted:
        survey["interrupted"] = interrupted
        survey["read_s"] = round(time.monotonic() - started, 2)
        return survey

    if left() > 0.5:
        survey["support"] = _support_readings(ex, foot)

    entities: list[dict[str, Any]] = []
    if left() > 0.5:
        entities = _entity_rows(ex)
    for row in entities:
        name = _name_of(row)
        survey["entities"][name] = survey["entities"].get(name, 0) + 1
        survey["entity_nearest"][name] = round(min(_num(row.get("dist"), 99.0),
                                                  survey["entity_nearest"].get(name, 99.0)), 1)

    interrupted = _interrupt(ex, state, health, entities)
    terrain = min((_num(row.get("dist"), 99.0) for row in rows if _name_of(row) in _TERRAIN), default=None)
    support = survey["support"]
    survey["open"] = bool((terrain is None or terrain > NEAR_HAZARD_M) or int(support.get("drop") or 0) >= 2)
    threats = [name for name in _THREATS if name in survey["entities"]]
    lava = survey["hazards"].get("lava")
    survey["safe"] = bool(
        (lava is None or lava > NEAR_HAZARD_M) and support.get("foot_solid") and not threats
    )
    survey["complete"] = not interrupted
    survey["interrupted"] = interrupted
    survey["read_s"] = round(time.monotonic() - started, 2)
    return survey


def _recent_survey(state, *, source_portal: Any = None) -> Optional[dict[str, Any]]:
    memo = memo_for(state)
    rows = memo.nether_landings()
    if not rows:
        return None
    row = rows[-1]
    if source_portal is not None and row.get("source_portal") != [int(v // 1) for v in source_portal]:
        return None
    if time.time() - _num(row.get("read_at"), 0.0) > SURVEY_FRESH_S:
        return None
    return row


def record_nether_landing(ex, state, *, source_portal=None, return_portal=None) -> Optional[dict[str, Any]]:
    """摸门时读一次落点并存进台账；同一扇门 10 分钟内不重读。"""
    if (row := _recent_survey(state, source_portal=source_portal)) is not None:
        return row
    survey = scout_nether_landing(ex, state, source_portal=source_portal)
    if survey is None:
        return None
    if return_portal is not None:
        survey["portal"] = list(return_portal)
    memo = memo_for(state)
    memo.record_nether_landing(survey)
    card_hit("C-1566", "摸门侦察已记录落点")
    if survey.get("biome"):
        try:
            memo.record_biome(survey["biome"], dimension="the_nether")
        except (KeyError, TypeError, ValueError):
            pass
    located = False
    for kind, key, danger in (("nether_fortress", "fortress", None), ("bastion_remnant", "bastion", "piglin")):
        entry = survey.get(key)
        if not entry or not entry.get("pos"):
            continue
        meta: dict[str, Any] = {
            "block": entry.get("name"), "survey": True,
            "dist": entry.get("dist"), "direction": entry.get("dir"),
        }
        if danger:
            meta["danger"] = danger
        try:
            memo.record_landmark(kind, entry["pos"], dimension="the_nether", meta=meta)
        except (KeyError, TypeError, ValueError):
            continue
        located = True
    if located:
        card_hit("C-1566", "看到要塞/堡垒，记下方向")
    return survey


def landing_survey_for(state) -> Optional[dict[str, Any]]:
    """正式进门前的行前清单用哪条侦察记录：优先匹配 16 格内已登记的主世界门。"""
    st = state.st if isinstance(getattr(state, "st", None), Mapping) else {}
    if _dimension(st) != "overworld":
        return None
    memo = memo_for(state)
    rows = [row for row in memo.nether_landings() if row.get("complete", True)]
    if not rows:
        return None
    try:
        here = _pos(st)
    except Replan:
        here = None
    portals = memo.active_portals(dimension="overworld")
    gate = None
    if here is not None and portals:
        gate = min(portals, key=lambda cell: _xz(here, cell))
        if _xz(here, gate) > 16.0:
            gate = None
    if gate is not None:
        for row in reversed(rows):
            source = row.get("source_portal")
            if source and _xz(source, gate) <= 2.0:
                return row
        if len(rows) == 1 and not rows[0].get("source_portal"):
            return rows[0]
        return None
    return rows[-1] if len(rows) == 1 else None


def current_survey(state) -> Optional[dict[str, Any]]:
    """当前这条命所在地的落点侦察：主世界按门匹配，下界按落点门就近匹配。"""
    st = state.st if isinstance(getattr(state, "st", None), Mapping) else {}
    if _dimension(st) != "nether":
        return landing_survey_for(state)
    try:
        here = _pos(st)
    except Replan:
        return None
    rows = [row for row in memo_for(state).nether_landings()
            if row.get("complete", True) and isinstance(row.get("portal"), (list, tuple))]
    if not rows:
        return None
    nearest = min(rows, key=lambda row: _xz(here, row["portal"]))
    return nearest if _xz(here, nearest["portal"]) <= 32.0 else None


def landing_gate_only(state) -> bool:
    """看到猪灵又没金甲：正式进门后压后深入目标。"""
    survey = current_survey(state)
    if not survey or not (survey.get("entities") or {}).get("piglin"):
        return False
    from .nether_open import wearing_gold_armor  # 延迟导入：nether_open 会反过来用本模块的权重提示

    if wearing_gold_armor(state):
        return False
    return not any(state.count(item) for item in ("golden_helmet", "golden_boots"))


def ensure_piglin_gold_armor(ex, state, survey: Optional[Mapping[str, Any]] = None):
    """C-1566：摸门看到猪灵就先用现成金锭合一件金靴；合不出不拦进门。"""
    row = survey if isinstance(survey, Mapping) else current_survey(state)
    if not row or not (row.get("entities") or {}).get("piglin"):
        return False
    from .nether_gold import ensure_gold_armor, prepare_nether_gold, wearing_gold_armor

    if wearing_gold_armor(state):
        return True
    if any(state.count(item) for item in ("golden_helmet", "golden_boots")):
        try:
            yield from ensure_gold_armor(ex, state, optional=True)
        except (ApiError, EnvBlocked, Replan):
            return False
        return wearing_gold_armor(state)
    # 四锭做金靴、留一锭当猪灵交易诱饵；不足就只在门边活动。
    if state.count("gold_ingot") < 5 or not state.count("crafting_table"):
        return False
    try:
        yield from prepare_nether_gold(ex, state, wear=True)
    except (ApiError, EnvBlocked, Replan) as exc:
        yield rec("craft_gold_armor", error_code=str(exc)[:80], purpose="nether_landing_survey")
        return False
    card_hit("C-1566", "看到猪灵，先合金靴再正式进门")
    return wearing_gold_armor(state)
