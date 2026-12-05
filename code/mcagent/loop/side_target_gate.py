"""候选期支线准入：地标、路线或现场条件不成立的支线不送进战略菜单。

选上就必然 env_blocked 的目标只是把一次失败搬进目标台账：`biome_quick_action` 在
没有深暗目标时也进过菜单，蜜脾/前哨站支线则把整段时间花在到不了的地标上。这里在
候选生成处就按三条硬条件筛掉（AGENTS.md §9 的三层分工不变，本模块只读状态）：

1. 所需地标/群系确实在 `WorldResourceMemo` 里有可定位锚点；
2. 该目标本身就是下一步（前置已满足）时，技能自己的 `blocked()` / `can_start()` 必须为真；
3. 地表地标 64 格内有可用路线；地下地标要有已记录的矿井或矿道接入。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

from ..cardhit import card_hit
from ..runtime import Replan
from ..skills.deep_dark import GOALS as DEEP_DARK_GOALS, mining_detour_target
from ..skills.items import bare

SURFACE_ROUTE_LIMIT_M = 64.0
# 64 格只约束“顺手支线”；60 分以上的主干/高价值支线仍按原有 ROI 与路线评估。
QUICK_SIDE_MAX_SCORE = 30
# 只有这类主世界地标才真的需要“到得了”：其它（下界/末地）地标由各自维度证据判断。
_OVERWORLD_SURFACE = frozenset({
    "bee_nest", "beehive", "village", "pillager_outpost", "meadow", "powder_snow",
    "savanna", "badlands", "swamp", "mangrove_swamp", "jungle", "goat", "jagged_peaks",
    "frozen_peaks", "snowy_slopes", "pale_garden", "warm_ocean", "warm_ocean_ruins",
    "archaeology", "parrot",
})
_OVERWORLD_UNDERGROUND = frozenset({
    "deep_dark", "ancient_city", "lush_caves", "axolotl", "trial_chambers",
    "trial_chambers_entrance", "trial_vault_ominous", "amethyst_geode", "mineshaft",
})
# 深暗必须真的下得去；试炼密室等有各自入口/路线复核，不再重复要求主矿井。
_DEEP_UNDERGROUND = frozenset({"deep_dark", "ancient_city"})
# 主线/终局链的支线前哨：已有专门的 stronghold/village 前置与返表逻辑，不按“顺手支线”限距。
MAINLINE_LANDMARK_GOALS = frozenset({"follow_ender_eye", "trade"})
# C-1561: `biome_quick_action` 只有记忆里已有具体目标坐标时才选，没有就 0 秒白跑。
_BIOME_ACTION_TARGETS = {
    "avoid_vibration": ("sculk_sensor", "calibrated_sculk_sensor", "sculk_catalyst", "sculk_shrieker"),
}
# 近场实体目标由各自的 48 格观测门判断，没锚点时不额外拦。
_EXACT_TARGETS = frozenset({
    "brush_armadillo", "ride_a_boat_with_a_goat", "spyglass_at_parrot", "tadpole_in_a_bucket",
    "axolotl_in_a_bucket", "kill_axolotl_target", "heart_transplanter", "tame_an_animal",
    "breed_an_animal",
})


def iron_tools_redundant(state) -> bool:
    """已持有铁镐（含钻石/下界合金镐）时不再把 iron_tools 当补镐候选。"""
    from ..skills.pick_budget import iron_pick_count

    return not state.inventory_dirty and iron_pick_count(state) > 0


def side_goal_entry_blocked(
    goal, state, status: Mapping[str, Any], memo, *,
    registry: Optional[dict] = None, chain: Sequence = (), side_trip: bool = False,
) -> str:
    """返回空串表示可进候选；否则给出直接写进“被挂起目标”的原因。

    `side_trip=True` 表示这是钻后支线：其 ROI、ETA 与 600 秒预算已由
    `side_trip_estimate` 定价，长距离本身是那条路径的显式选择，不再重复套 64 格。
    """
    from .goals import CORE_MAINLINE_GOALS, unmet_required_landmarks

    if (not goal.requires_landmarks or goal.id in CORE_MAINLINE_GOALS
            or goal.id in MAINLINE_LANDMARK_GOALS):
        return ""
    if state.world_scope()[0] != "overworld":
        return ""
    if goal.id not in _EXACT_TARGETS and (unmet := unmet_required_landmarks(goal, memo, state=state)):
        return f"所需地标尚未探明：{','.join(unmet)}"
    # 目标本身是下一步才用技能自己的门槛；还有前置要先做时，候选是为了展开那条前置链。
    if len(chain) <= 1 and (reason := _cannot_start(goal, state, registry)):
        return f"技能当前不可启动：{reason}"
    if goal.id in _EXACT_TARGETS:
        return ""  # 近场实体目标由 48 格观测门与技能自身的目标搜索负责。
    if goal.id in DEEP_DARK_GOALS and mining_detour_target(state, status, memo, goal.id):
        return ""  # Bounded underground detours do not require a surface-to-mine route or biome pin.
    if reason := _route_blocked(
        goal, state, status, memo,
        distance_cap=not side_trip and goal.score <= QUICK_SIDE_MAX_SCORE,
    ):
        return reason
    return _biome_action_target_blocked(goal, state, memo)


def _biome_action_target_blocked(goal, state, memo) -> str:
    """C-1561：深暗避震等群系顺手动作要先有具体目标方块坐标，不能只凭群系名入选。"""
    if getattr(goal, "skill", "") != "biome_quick_action":
        return ""
    action = str(goal.args_dict.get("action") or "")
    tags = _BIOME_ACTION_TARGETS.get(action)
    if not tags:
        return ""
    dim = state.world_scope()[0]
    if any(memo.landmarks(tag, dimension=dim) for tag in tags):
        return ""
    card_hit("C-1561", f"{action} 记忆里没有具体目标坐标，不送进候选")
    return f"记忆里没有 {action} 的目标坐标，先探索记录再选"


def _cannot_start(goal, state, registry: Optional[dict]) -> str:
    cls = (registry or {}).get(goal.skill)
    if cls is None:
        return ""
    try:
        if blocked := cls.blocked(state):
            return str(blocked)
    except Exception:  # Menu rendering must not fail on one skill's best-effort gate.
        return ""
    try:
        skill = cls(**goal.args_dict)
    except (TypeError, ValueError, KeyError):
        try:
            skill = cls()
        except (TypeError, ValueError, KeyError):
            return ""
    try:
        return "" if skill.can_start(state) else f"{goal.skill} 的 can_start 为假"
    except Exception:  # A non-boolean gate is not evidence that the trip is impossible.
        return ""


def _route_blocked(goal, state, status: Mapping[str, Any], memo, *, distance_cap: bool) -> str:
    if _in_hand_evidence(goal, state, memo):
        return ""  # 蜜脾/已涂铜块/近场掠夺者可以就地完成，不依赖地标出行。
    dim = state.world_scope()[0]
    underground_ok: Optional[bool] = None
    failures: list[str] = []
    for req in goal.requires_landmarks:
        tags = [bare(tag) for tag in str(req).split("|") if bare(tag)]
        if not tags or any(tag not in _OVERWORLD_SURFACE and tag not in _OVERWORLD_UNDERGROUND for tag in tags):
            continue  # 含非主世界地标（下界/末地），不套地表/矿道门槛。
        cells = _route_cells(state, status, memo, tags, dim)
        if not cells:
            if any(memo.has_landmark(tag, dimension=dim) for tag in tags):
                failures.append(f"{req}（地标路线冷却或无可用锚点）")
            else:
                failures.append(f"{req}（记忆里没有可定位地标锚点）")
            continue
        surface_tags = [tag for tag in tags if tag in _OVERWORLD_SURFACE]
        under_tags = [tag for tag in tags if tag in _OVERWORLD_UNDERGROUND]
        surface_cells = [cell for tag, cell in cells if tag in surface_tags]
        surface_ok = False
        if surface_cells:
            nearest = _nearest_distance(status, surface_cells)
            surface_ok = nearest is not None and (not distance_cap or nearest <= SURFACE_ROUTE_LIMIT_M)
        under_ok = False
        if any(tag in under_tags for tag, _ in cells):
            if not set(under_tags) & _DEEP_UNDERGROUND:
                under_ok = True  # 试炼密室等由各自入口/路线门复核。
            else:
                if underground_ok is None:
                    underground_ok = _underground_access(state, status, memo)
                under_ok = underground_ok
        if surface_ok or under_ok:
            continue
        if under_tags and not surface_tags:
            why = "地下地标无已知矿井或矿道接入"
        elif under_tags:
            why = f"地表路线超 {SURFACE_ROUTE_LIMIT_M:g} 格且地下地标无矿道接入"
        else:
            why = f"地表路线超过 {SURFACE_ROUTE_LIMIT_M:g} 格" if surface_cells else "没有可站位锚点"
        failures.append(f"{req}（{why}）")
    if failures:
        return "支线路线未就绪：" + "；".join(failures)
    return ""


def _in_hand_evidence(goal, state, memo) -> bool:
    """已在手上的目标条件：不用去地标也能完成，交给技能自己处理。"""
    from .goals import has_ominous_bottle_source, waxed_copper_nearby

    if goal.id == "wax_on" and state.count("honeycomb"):
        return True
    if goal.id == "wax_off" and waxed_copper_nearby(state, state.st, memo):
        return True
    if goal.id == "prep_ominous_bottle":
        return bool(has_ominous_bottle_source(state, state.snapshot(), memo))
    return False


def _route_cells(state, status: Mapping[str, Any], memo, tags: Sequence[str], dim: str) -> list[tuple[str, Any]]:
    from ..skills.landmark_nav import available_landmark_anchors, landmark_route_cooling

    cells: list[tuple[str, Any]] = []
    for tag in tags:
        if landmark_route_cooling(state, status, tag, memo):
            continue
        cells.extend((tag, cell) for cell in available_landmark_anchors(
            memo, memo.biome_or_landmark_positions(tag, dimension=dim), dimension=dim,
        ))
    return cells


def _nearest_distance(status: Mapping[str, Any], cells: Sequence) -> Optional[float]:
    from ..skills.sightline import block_center, feet_pos

    try:
        origin = feet_pos(status)
    except Replan:
        return None
    best: Optional[float] = None
    for cell in cells:
        distance = math.dist(origin, block_center(cell))
        best = distance if best is None else min(best, distance)
    return best


def _underground_access(state, status: Mapping[str, Any], memo) -> bool:
    """矿道接入：站在已知矿道里，或本局已记录主矿井/矿道网，才算下得去。"""
    from ..skills.mine_return import is_in_known_mine
    from ..skills.night_shelter import covered_landmark_mine
    from ..skills.surface_return import is_underground

    pos = status.get("pos")
    try:
        if is_underground(state) or covered_landmark_mine(state, status):
            return True
        if pos is not None and is_in_known_mine(state, pos, recorded_only=True):
            return True
    except (Replan, TypeError, ValueError):
        pass
    if (isinstance(pos, Sequence) and len(pos) >= 2 and type(pos[1]) in (int, float)
            and math.isfinite(pos[1]) and pos[1] < 40):
        return True  # 已经在地下，天然洞穴也算接入；只拦还在地表的候选。
    if memo.get_mine_shaft(dimension="overworld") or memo.mine_network(dimension="overworld"):
        return True
    return memo.has_landmark("mineshaft", dimension="overworld")
