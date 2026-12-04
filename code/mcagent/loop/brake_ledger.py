"""Per-character, per-world-epoch failure history; no world reads or actions."""
from __future__ import annotations

import math
import re
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from ..cardhit import card_hit
from ..runtime import EnvBlocked
from ..skills.brake_remedies import can_remedy_locally, canopy_landing_failed
from ..skills.camp_field import field_work_blocker, pressure_chests, record_inventory_full
from ..skills.camp_plan import compute_field_deposit_plan, has_chest_or_materials
from ..skills.declutter import select_junk
from ..skills.iron import iron_shaft_exhausted
from ..skills.mine_return import recorded_workings
from ..skills.night_shelter import is_night_shelter_window
from ..skills.sightline import block_cell
from ..skills.surface_return import is_underground
from ..skills.workstations import MineTableUnavailable, TempStationUnavailable

if TYPE_CHECKING:
    from ..runtime import State
    from ..skills.base import Skill
    from ..skills.mine_return import Cell

_WINDOW_S = 900.0
_RADIUS_SQ = 12.0 ** 2
_MINING_HEIGHT = 8.0
_MINING_SKILLS = frozenset({"mine_diamond", "smelt_iron", "mine_stone", "resume_mine_trail"})
_PICK_FAILURES = ("耐久", "补镐", "无所需镐")
_INVENTORY_FULL_MESSAGES = ("背包已满", "物品栏已满", "无处拾取", "先腾格")
RELOCATION_DISTANCE = 24.0
_ALWAYS_EXEMPT = frozenset({"emergency_escape", "night_shelter", "eat_food"})
_UNCOUNTED = frozenset({"completed", "safety_preempted", "session_interrupted"})
_PORTAL_SKILLS = frozenset({"build_and_enter_portal", "mine_obsidian"})
_FOOD_HOME_FOOTING = "返家前未确认井口落脚"
_MINE_TABLE_SKILL = "craft_iron_gear"
_SKILL_COOLDOWN_GROUPS = dict.fromkeys(_PORTAL_SKILLS, "nether_portal") | {
    "gather_food": "gather_food",
    _MINE_TABLE_SKILL: _MINE_TABLE_SKILL,
}
_SKILL_COOLDOWN_S = 600.0
_MINE_TABLE_COOLDOWN_S = 30.0
_NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
_TRIPLE = rf"{_NUMBER}\s*,\s*{_NUMBER}\s*,\s*{_NUMBER}"
_DYNAMIC_DETAIL = re.compile(rf"\(\s*{_TRIPLE}\s*\)|\[\s*{_TRIPLE}\s*\]|{_TRIPLE}|{_NUMBER}")

Point = tuple[float, float | None, float]
Scope = tuple[tuple[str, int, int], str | None, str | None]
Remedy = tuple[str, dict[str, Any]]

_TEMP_WORKSITE_PREDICATES = frozenset({
    "covered_station:crafting_table", "covered_station:furnace",
    "safe_placement_site:crafting_table", "clear_site:crafting_table",
    "field_stash_spot",  # camp_field owns the per-stance retry window.
})
_TEMP_WORKSITE_REASONS = (
    "铜炉装料没有找到已核实可达的工作台", "可安全放台的空位", "可保留退路的放台位",
    "室内工位已不满足净空、承重或触达条件", "当前站位没有安全工位",
    "避难所没有安全工作台位", "避难所没有安全熔炉位", "安全放炉位",
)


def temporary_worksite_failure(reason: str, error: BaseException | Mapping | None) -> bool:
    predicate = error.get("missing_predicate") if isinstance(error, Mapping) else getattr(error, "missing_predicate", None)
    return isinstance(error, TempStationUnavailable) or predicate in _TEMP_WORKSITE_PREDICATES or any(
        term in reason for term in _TEMP_WORKSITE_REASONS
    )


def remedy_for(
    skill_name: str, reason: str, error: BaseException | Mapping | None, *,
    state: State | None = None, is_night: bool = False,
) -> Remedy | None:
    """Return a semantic dispatch offer, not a guarantee that terrain permits it."""
    detail = error if isinstance(error, Mapping) else {}
    pred = detail.get("missing_predicate") or getattr(error, "missing_predicate", "")
    code = str(detail.get("code") or getattr(error, "code", "")).lower()
    if temporary_worksite_failure(reason, error):
        return None
    if code in ("interrupted", "dead", "not_connected", "server_changed") or "抢占" in reason:
        return None
    # Placing an empty furnace cannot recover output from an existing lease.
    if pred == "leased_furnace_reachable" or "未到达交互距离" in reason or "接近格仍在退避" in reason:
        card_hit("C-815", "租约炉接近失败不派工位补救")
        return None
    if "无法到达交互距离" in reason:
        card_hit("C-835", "熟食炉无法到达交互距离，不派空炉补救")
        return None
    # The build skill already handles night fallback; a pit cannot fix the missing foundation.
    if skill_name == "build_spawn_shelter" and "平坦" in reason and "地基" in reason:
        if is_night:
            card_hit("C-878", "夜间建棚平坦地基选址失败不再重复派挖洞补救")
        else:
            card_hit("C-835", "白天避难所无平坦地基，不派夜间挖坑")
        return None
    if skill_name == "descend_canopy" and canopy_landing_failed(reason):
        condition = "leaves"
    elif (any(text in reason for text in ("落点不稳", "干燥实底", "站立承重"))
          or "未确认" in reason and "承重" in reason):
        condition = "footing"
    elif pred in ("station_ready:crafting_table", "station_ready:furnace"):
        condition = pred.removeprefix("station_ready:")
    elif "工作台" in reason:
        condition = "crafting_table"
    elif "空炉" in reason or "放炉位" in reason:
        condition = "furnace"
    else:
        return None
    # Only log vetoes when the old classifier would actually have offered a remedy.
    if (skill_name == "build_spawn_shelter" and ("地基" in reason or "选址" in reason)
            and any(text in reason for text in ("不可达", "无法试放", "无法安全接近"))):
        card_hit("C-904", "避难所选址或地基不可达，不派就地补救")
        return None
    if any(text in reason for text in ("无可达工作台", "安全工位", "安全放炉位",
                                       "可安全放台的空位", "无法安全就地补造")):
        card_hit("C-904", "技能已确认无安全工位或放置位，不派就地补救")
        return None
    if state is not None and not can_remedy_locally(state, condition, reason=reason):
        return None
    return "remedy_condition", {"condition": condition}


def _scope(state: State, status: dict) -> Scope:
    return state.world_scope(), status.get("server"), status.get("username")


def position(status: dict) -> Point | None:
    pos = status.get("pos")
    if isinstance(pos, (tuple, list)) and len(pos) == 3:
        x, y, z = pos
        if isinstance(x, (int, float)) and isinstance(z, (int, float)) and math.isfinite(x) and math.isfinite(z):
            return x, y if isinstance(y, (int, float)) and math.isfinite(y) else None, z
    return None


def _distance_sq(a: Point, b: Point) -> float:
    return (a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2


def _same_area(name: str, a: Point, b: Point) -> bool:
    return _distance_sq(a, b) <= _RADIUS_SQ and (
        name not in _MINING_SKILLS
        or (a[1] is not None and b[1] is not None and abs(a[1] - b[1]) <= _MINING_HEIGHT)
    )


def _mine_workings(state: State, pos: Point):
    if pos[1] is None or state.is_in_sealed_shelter() or not is_underground(state):
        return ()
    return recorded_workings(state, (pos[0], pos[1], pos[2]))


def _pick_replacement(state: State, name: str, code: str, message: str) -> str | None:
    if name not in _MINING_SKILLS or not (
        code == "miningtoolunavailable" or any(term in message for term in _PICK_FAILURES)
    ):
        return None
    if name == "mine_diamond":
        if state.count("iron_ingot") >= 3:
            return "iron_pickaxe"
    elif state.count("cobblestone") >= 3 and state.count("stick") >= 2:
        return "stone_pickaxe"
    card_hit("C-835", "补镐材料不足，按普通失败计数")
    return None


def _exempt(name: str, safety_return: bool, *, code: str = "", message: str = "") -> bool:
    if name == "return_to_surface":
        return (
            safety_return or code == "interrupted"
            or "返表遇险" in message or "交还安全调度" in message
        )
    return name in _ALWAYS_EXEMPT


@dataclass(frozen=True, slots=True)
class _Failure:
    code: str
    reason: str
    pos: Point
    at: float


@dataclass(frozen=True, slots=True)
class Response:
    skill: str
    reason: str
    n: int
    action: Literal["remedy", "area_ban", "relocate", "shaft_redirect", "skill_cooldown"]
    until: float
    center: Point
    remedy: Remedy | None = None
    pick_replacement: bool = False
    args: dict[str, Any] | None = None
    retry_error: EnvBlocked | None = None
    shaft_entry: Cell | None = None
    after_ascent: bool = False

    def payload(self) -> dict:
        return {"skill": self.skill, "reason": self.reason, "n": self.n, "action": self.action, "until": self.until}


@dataclass(frozen=True, slots=True)
class Relocation:
    scope: Scope
    origin: Point
    center: Point

    @classmethod
    def start(cls, state: State, center: Point) -> Relocation | None:
        status = state.st
        origin = position(status)
        return None if origin is None else cls(_scope(state, status), origin, center)

    def confirmed(self, state: State) -> bool:
        st = state.st
        pos = position(st)
        # Verify the landing, not the requested waypoint or its move receipt.
        return (pos is not None and _scope(state, st) == self.scope and st.get("on_ground") is True
                and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire"))
                and _distance_sq(pos, self.origin) >= RELOCATION_DISTANCE ** 2
                and _distance_sq(pos, self.center) > _RADIUS_SQ)


class _Ledger:
    def __init__(self, scope: Scope) -> None:
        self.scope = scope
        self.failures: dict[str, deque[_Failure]] = {}
        self.bans: dict[str, dict[tuple[str, str, Point], float]] = {}
        self.streaks: dict[str, tuple[tuple[str, str], int]] = {}
        self.skill_cooldowns: dict[str, float] = {}
        self.pending: dict[str, Response] = {}
        self.started_redirect: tuple[Response, Cell, int] | None = None


def _normalize_reason(message: str) -> str:
    return " ".join(_DYNAMIC_DETAIL.sub("", message).split())


def _skill_cooldown_reason(name: str, outcome: str, message: str, error: BaseException | None) -> tuple[str, str] | None:
    if name in _PORTAL_SKILLS and outcome == "env_blocked":
        return getattr(error, "missing_predicate", ""), _normalize_reason(message)
    if name == "gather_food" and outcome in ("replan", "env_blocked") and message.strip() == _FOOD_HOME_FOOTING:
        return "", _FOOD_HOME_FOOTING
    if (name == _MINE_TABLE_SKILL and outcome == "replan"
            and isinstance(error, MineTableUnavailable) and not error.nearby_hostile):
        return ("mine_table_supplies" if error.missing_supplies else "mine_table"), _normalize_reason(message)
    return None


def _record_skill_cooldown(
    state: State, name: str, group: str, reason: tuple[str, str] | None, *,
    now: float, main_path: bool,
) -> Response | None:
    status = state.st
    scope = _scope(state, status)
    ledger = getattr(state, "_brake_ledger", None)
    if ledger is None or ledger.scope != scope:
        if reason is None:
            return None
        state._brake_ledger = ledger = _Ledger(scope)
    if reason is None:
        ledger.streaks.pop(name, None)
        return None
    if now < ledger.skill_cooldowns.get(group, 0.0):
        return None

    previous = ledger.streaks.get(name)
    n = previous[1] + 1 if previous is not None and previous[0] == reason else 1
    mine_table = name == _MINE_TABLE_SKILL
    if n < (2 if mine_table else 3):
        ledger.streaks[name] = reason, n
        return None

    # One deadline for both portal skills. No pre-cooldown streak survives expiry.
    cooldown_skills = _PORTAL_SKILLS if name in _PORTAL_SKILLS else (name,)
    for skill in cooldown_skills:
        ledger.streaks.pop(skill, None)
    until = ledger.skill_cooldowns[group] = now + (_MINE_TABLE_COOLDOWN_S if mine_table else _SKILL_COOLDOWN_S)
    if mine_table:
        card_hit("C-1337", f"{name} 矿道工位同因连败两次，冷却 {_MINE_TABLE_COOLDOWN_S:g} 秒，不挂外迁")
    else:
        card_hit("C-1314", f"{group}: {name} 同因连续失败三次，启动跨区块 600 秒冷却")
    if (pos := position(status)) is not None:
        label = reason[1][:60]
        if main_path and not mine_table:
            ledger.pending["relocate"] = Response(name, label, n, "relocate", until, pos)
        return Response(name, label, n, "skill_cooldown", until, pos)
    return None


def skill_cooling(name: str, state: State, *, now: float) -> bool:
    group = _SKILL_COOLDOWN_GROUPS.get(name)
    if group is None or (ledger := getattr(state, "_brake_ledger", None)) is None:
        return False
    return ledger.skill_cooldowns.get(group, 0.0) > now and ledger.scope == _scope(state, state.st)


def record_failure(
    state: State, name: str, outcome: str, code: str, message: str, error: BaseException | None,
    *, now: float, safety_return: bool = False, main_path: bool = False,
    args: dict[str, Any] | None = None, client: object | None = None,
    shaft_redirect: int = 0,
) -> Response | None:
    if (group := _SKILL_COOLDOWN_GROUPS.get(name)) is not None and (
        outcome not in _UNCOUNTED or outcome == "completed"
    ):
        reason = _skill_cooldown_reason(name, outcome, message, error)
        response = _record_skill_cooldown(state, name, group, reason, now=now, main_path=main_path)
        if reason is not None:
            # A second area streak could immediately re-ban after the shared cooldown.
            return response
    if outcome in _UNCOUNTED:
        return None
    if temporary_worksite_failure(message, error):
        card_hit("C-981", "临时工位未就绪不累计区域失败或挂补救")
        return None
    exempt = _exempt(name, safety_return, code=code, message=message)
    if exempt and name == "return_to_surface" and not safety_return:
        card_hit("C-884", "常规返表遇险交还安全调度，不记为区域失败")
        return None
    status = state.st
    pos = position(status)
    if pos is None or (name in _MINING_SKILLS and pos[1] is None):
        return None
    scope = _scope(state, status)
    ledger = getattr(state, "_brake_ledger", None)
    if ledger is None or ledger.scope != scope:
        state._brake_ledger = ledger = _Ledger(scope)
    started = ledger.started_redirect
    if started is not None and started[0].skill == name and started[0].n == shaft_redirect:
        ledger.started_redirect = None
    else:
        started = None
    reason = _normalize_reason(message)[:60]
    if any(term in message for term in _INVENTORY_FULL_MESSAGES):
        code = "inventory_full"
    if code != "inventory_full" and (pick := _pick_replacement(state, name, code, message)):
        response = Response(name, reason, 1, "remedy", now + _WINDOW_S, pos, ("craft_gear", {"item": pick}),
                            pick_replacement=True)
        ledger.pending["remedy"] = response
        card_hit("C-794", "缺镐类失败只补镐不计外迁")
        return response

    failures = ledger.failures.setdefault(name, deque())
    while failures and now - failures[0].at > _WINDOW_S:
        failures.popleft()
    n = 1
    center = pos
    for entry in reversed(failures):
        if entry.code != code or entry.reason != reason:
            continue
        if (name in _MINING_SKILLS and _distance_sq(entry.pos, pos) <= _RADIUS_SQ
                and not _same_area(name, entry.pos, pos)):
            card_hit("C-794", "挖掘类连撞按三维区域计数")
            continue
        if _same_area(name, entry.pos, pos):
            n += 1
            center = entry.pos
    failures.append(_Failure(code, reason, pos, now))

    remedy = None
    if code == "inventory_full":
        record_inventory_full(state)
        field_option = (not field_work_blocker(state, status)
                        and (has_chest_or_materials(state) or pressure_chests(state, status))
                        and compute_field_deposit_plan(state))
        if not field_option and (n > 2 or not select_junk(state)):
            card_hit("C-835", "背包满不是地形失败，不换井、不禁区、不外迁")
            return None
        remedy = ("drop_junk", {})
        card_hit("C-835", "记录本地库存补救请求，不按地形失败外迁")
    elif n == 2:
        remedy = remedy_for(name, message, error, state=state, is_night=is_night_shelter_window(status))
    if remedy is not None:
        response = Response(name, reason, n, "remedy", now + _WINDOW_S, pos, remedy)
        ledger.pending["remedy"] = response
        if code != "inventory_full":
            card_hit("C-782", "同地同因第二次失败转补救")
        return response
    if n < 3 or exempt:
        return None
    workings = _mine_workings(state, pos) if name in _MINING_SKILLS else ()
    if workings and n < 5 and not iron_shaft_exhausted(client, state, workings):
        stuck = False
        if started is not None and outcome == "env_blocked" and isinstance(error, EnvBlocked):
            previous, start_cell, diamonds = started
            if (previous.until > now and previous.shaft_entry == workings[0] and previous.reason == reason
                    and previous.retry_error is not None
                    and previous.retry_error.missing_predicate == error.missing_predicate
                    and (name != "mine_diamond" or state.count("diamond") <= diamonds)):
                cell = block_cell(pos)
                stuck = _distance_sq(start_cell, cell) <= 1 and abs(start_cell[1] - cell[1]) <= 1
        if not stuck:
            response = Response(name, reason, n, "shaft_redirect", now + _WINDOW_S, pos, args=args,
                                retry_error=error if isinstance(error, EnvBlocked) else None, shaft_entry=workings[0])
            ledger.pending["shaft_redirect"] = response
            card_hit("C-794", "矿井内第三次失败改井底换向续挖")
            return response
        card_hit("C-934", "同井同格换向后仍遇相同环境阻塞，跳过再次换向")
    if (queued := ledger.pending.get("shaft_redirect")) is not None and queued.skill == name:
        del ledger.pending["shaft_redirect"]
    until = now + (600 if n == 3 else 1200 if n == 4 else 1800)
    bans = ledger.bans.setdefault(name, {})
    for key, expiry in tuple(bans.items()):
        if expiry <= now:
            del bans[key]
    bans[code, reason, center] = until
    if n == 3:
        card_hit("C-782", "同地同因第三次失败区域禁用")
    if main_path or workings:
        ledger.pending["relocate"] = Response(name, reason, n, "relocate", until, center)
    return Response(name, reason, n, "area_ban", until, center)


def defer_relocation(state: State, response: Response, *, returning: bool = False) -> None:
    if returning and not response.after_ascent and response.skill in _MINING_SKILLS:
        response = replace(response, after_ascent=True)
    state._brake_ledger.pending["relocate"] = response


def defer_redirect(state: State, response: Response) -> None:
    state._brake_ledger.pending["shaft_redirect"] = response


def start_redirect(state: State, skill: Skill) -> None:
    """Consume the hint only when safety and prerequisite gates allow actual dispatch."""
    ledger = getattr(state, "_brake_ledger", None)
    if ledger is not None and (response := ledger.pending.get("shaft_redirect")) is not None:
        if response.skill == skill.name and response.n == skill.shaft_redirect:
            del ledger.pending["shaft_redirect"]
            status = state.st
            if ledger.scope == _scope(state, status) and (pos := position(status)) is not None and pos[1] is not None:
                diamonds = state.count("diamond") if skill.name == "mine_diamond" else 0
                ledger.started_redirect = (response, block_cell(pos), diamonds)


def area_ban_remaining(name: str, state: State, *, now: float | None = None, safety_return: bool = False) -> float:
    ledger = getattr(state, "_brake_ledger", None)
    if ledger is None or _exempt(name, safety_return) or not (bans := ledger.bans.get(name)):
        return 0.0
    status = state.st
    pos = position(status)
    if pos is None or ledger.scope != _scope(state, status):
        return 0.0
    now = time.monotonic() if now is None else now
    return max((until - now for (_, _, center), until in bans.items()
                if until > now and _same_area(name, center, pos)), default=0.0)


def area_banned(name: str, state: State, *, now: float | None = None, safety_return: bool = False) -> bool:
    return area_ban_remaining(name, state, now=now, safety_return=safety_return) > 0.0


def take_response(state: State, *, now: float, pick_only: bool = False) -> Response | None:
    ledger = getattr(state, "_brake_ledger", None)
    if ledger is None or not ledger.pending:
        return None
    status = state.st
    pos = position(status)
    if pos is None or ledger.scope != _scope(state, status):
        return None
    if pick_only and not ((remedy := ledger.pending.get("remedy")) and remedy.pick_replacement):
        return None
    for action in ("remedy",) if pick_only else ("remedy", "shaft_redirect", "relocate"):
        response = ledger.pending.pop(action, None)
        if response is None or now >= response.until:
            continue
        if not (response.after_ascent or _same_area(response.skill, response.center, pos)):
            continue
        if action == "shaft_redirect":
            workings = _mine_workings(state, pos)
            if not workings or workings[0] != response.shaft_entry:
                continue
        return response
    return None
