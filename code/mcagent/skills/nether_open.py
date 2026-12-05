"""下界开局顺序、岛上边界与回程路标（C-1520 第 1 部分）。

进下界后的固定顺序：门边碉堡 → 门边大范围指纹扫描写台账 → 按「近、分高、安全」挑要塞或堡垒
→ 都没有才螺旋探索。所有落点必须离已记下界虚空边至少 24 格、离门不超过 160 格、Y<120；
每离开门一段距离就把安全落脚点约 8 格一个记成回程路标，供 `nether_return` 反走回门。

本模块是纯决策/观察层：不直接发动作，只读 `/status`、`/find_blocks` 与 `WorldResourceMemo`。
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import Param, Skill, rec
from .items import STONE_OR_BETTER_PICKS, bare, best_pickaxe
from .registry import register
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

NETHER_DIMS = frozenset({"the_nether", "nether"})
_NETHER_BIOMES = frozenset({"nether_wastes", "soul_sand_valley", "crimson_forest", "warped_forest", "basalt_deltas"})

# 门边扫描：/find_blocks 指定 types 时规范允许到半径 128（api-spec §4.1）。
NETHER_SCAN_RADIUS = 112
NETHER_SCAN_MIN = 96
NETHER_SCAN_MAX = 128
NETHER_SCAN_LIMIT = 64
FORTRESS_BLOCKS = ("nether_bricks", "nether_brick_fence", "nether_brick_stairs", "nether_wart")
BASTION_BLOCKS = ("polished_blackstone_bricks", "gilded_blackstone",
                  "cracked_polished_blackstone_bricks", "chiseled_polished_blackstone")
RESOURCE_BLOCKS = ("nether_gold_ore", "glowstone", "crying_obsidian", "ancient_debris", "nether_quartz_ore")

SCAN_KIND = "nether_opening_scan"
TRAIL_KIND = "nether_trail"
DOOR_KIND = "portal_verified"

TRAIL_STEP = 8.0          # 回程路标间距（格）
TRAIL_DEDUPE = 5.0        # 同一点附近不再重复记
TRAIL_MAX = 96            # 单局最多保留的路标数
VOID_MARGIN = 24.0        # 落点必须离已记下界虚空边超过 24 格
DOOR_RANGE = 160.0        # 离门超过 160 格不再远行
CEIL_Y = 120              # 基岩顶以上不去
SAFETY_HP = 14.0          # 每趟出发前血 ≥14
SAFETY_FOOD = 4           # 每趟出发前背包有 ≥4 份食物
TRIP_MAX_S = 1200.0       # 下界连续停留 20 分钟就回主世界

# 第 2 部分：避险回门的触发线（nether_return 也用这些常量，单一真相源）。
BAIL_HP = 10.0
BAIL_FOOD = 6.0
GHAST_RANGE = 40.0
PICK_MIN_FRACTION = 0.15
LOOT_RODS = 2
FREE_SLOTS_MIN = 3

# 第 2 部分：下界死亡回收门槛。
CORPSE_DOOR_DIST = 48.0
CORPSE_TRANSIT_S = 45.0
CORPSE_APPROACH_RESERVE_S = 30.0


def _norm_dim(value: Any) -> str:
    raw = bare(value).strip().lower()
    return {"nether": "the_nether", "end": "the_end"}.get(raw, raw or "overworld")


def in_nether(st: Mapping[str, Any] | None) -> bool:
    return _norm_dim((st or {}).get("dimension")) == "the_nether"


def _pos3(raw: Any) -> tuple[float, float, float] | None:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 3:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in raw):
        return None
    return float(raw[0]), float(raw[1]), float(raw[2])


def _cell3(raw: Any) -> tuple[int, int, int] | None:
    pos = _pos3(raw)
    return None if pos is None else tuple(int(math.floor(v)) for v in pos)  # type: ignore[return-value]


# ---------------------------------------------------------------- 门与边界

def door_cell(memo: Any, origin: Any = None) -> tuple[int, int, int] | None:
    """最近的下界活动门（已由 record_active_portal 记过；不在纸上算缩放坐标）。"""
    cells = tuple(memo.active_portals(dimension="the_nether"))
    if not cells:
        return None
    anchor = _pos3(origin)
    if anchor is None:
        return tuple(cells[0])
    return tuple(min(cells, key=lambda cell: math.dist(anchor, cell)))


def destination_allowed(pos: Any, memo: Any, *, door: Any = None) -> bool:
    """下界远行/螺旋落点准入：Y<120、离门 ≤160、离已记虚空边 >24 格。"""
    target = _pos3(pos)
    if target is None:
        return False
    if target[1] >= CEIL_Y:
        return False
    if door is not None and math.dist(target, tuple(door)) > DOOR_RANGE:
        return False
    return not memo.is_near_void_edge((target[0], target[2]), dimension="the_nether", margin=VOID_MARGIN)


def void_below_offsets() -> tuple[int, ...]:
    """返程/落点体检时向下采样的高度偏移（连续空气即虚空边）。"""
    return (1, 2, 4, 8, 12)


def _normalized_hits(response: Any) -> list[dict[str, Any]]:
    """`/find_blocks` 明细（list）与摘要（name -> {nearest, dist}）都归一成带 pos 的行。"""
    if not isinstance(response, Mapping):
        return []
    raw = response.get("blocks")
    if isinstance(raw, Mapping):
        rows = [{"name": name,
                 "pos": (summary.get("nearest") if summary.get("nearest") is not None else summary.get("pos"))}
                for name, summary in raw.items() if isinstance(summary, Mapping)]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        rows = [row for row in raw if isinstance(row, Mapping)]
    else:
        return []
    return [{**row, "name": bare(row.get("name")).strip().lower(), "pos": list(row["pos"])}
            for row in rows
            if row.get("pos") is not None and bare(row.get("name")).strip()]


# ---------------------------------------------------------------- 台账

def scan_recorded(memo: Any) -> bool:
    return memo.has_landmark(SCAN_KIND, dimension="the_nether")


def scan_due(state: Any, memo: Any = None, *, st: Mapping[str, Any] | None = None) -> bool:
    """刚进下界且碉堡已建、还没做过门边大范围扫描。"""
    snapshot = st if st is not None else (state.st or {})
    if not in_nether(snapshot):
        return False
    if snapshot.get("ready") is False or snapshot.get("alive") is False:
        return False
    memo = memo if memo is not None else memo_for(state)
    camp = memo.get_camp(dimension="the_nether")
    if not isinstance(camp, Mapping) or int(camp.get("shelter_tier", 0) or 0) < 1:
        return False
    return not scan_recorded(memo)


def nether_ledger(state: Any, memo: Any = None) -> dict[str, Any]:
    """下界地标台账：门边扫描是否做过，以及已记的要塞/堡垒锚点与已见群系。"""
    memo = memo if memo is not None else memo_for(state)
    return {
        "scanned": scan_recorded(memo),
        "fortress": tuple(memo.landmarks("nether_fortress", dimension="the_nether")),
        "bastion": tuple(memo.landmarks("bastion_remnant", dimension="the_nether")),
        "biomes": frozenset(memo.biomes(dimension="the_nether") & _NETHER_BIOMES),
        "door": door_cell(memo),
    }


def wearing_gold_armor(state: Any) -> bool:
    armor = (state.inventory or {}).get("armor") or {}
    if not isinstance(armor, Mapping):
        return False
    return any(bare((armor.get(slot) or {}).get("name")).startswith("golden_")
               for slot in ("head", "torso", "chest", "legs", "feet"))


def _travel_floor_missing(state: Any, st: Mapping[str, Any]) -> str:
    """每趟出发前的底线：血 ≥14、背包 ≥4 份食物、镐不是木镐。返回缺失原因。"""
    from .survival_food import inventory_food_restore  # 延迟导入：避免 survey → 本模块 → 食物链的加载顺序问题

    if float(st.get("health", 20) or 0) < SAFETY_HP:
        return f"blood<{SAFETY_HP:g}"
    if inventory_food_restore(state) < SAFETY_FOOD:
        return f"food<{SAFETY_FOOD}"
    pick = best_pickaxe(state)
    if pick is None or pick not in STONE_OR_BETTER_PICKS:
        return "pick<stone"
    return ""


NETHER_ORDER_GOALS = frozenset({
    "find_fortress", "obtain_blaze_rod", "find_bastion", "loot_bastion", "explore_nether",
    "obtain_crying_obsidian", "distract_piglin", "hunt_blaze", "hunt_wither_skull",
})


def nether_order_weight(goal_id: str, state: Any, memo: Any = None, *, st: Mapping[str, Any] | None = None) -> float:
    """按「近、分高、安全」给下界目标排序权重；离开门边时先看台账。

    只影响下界线路目标；其它目标一律返回 1.0，不改变主世界/铁器阶段原有排序。
    """
    if goal_id not in NETHER_ORDER_GOALS:
        return 1.0
    snapshot = st if st is not None else (state.st or {})
    if not in_nether(snapshot) and goal_id not in ("find_fortress", "find_bastion", "explore_nether"):
        return 1.0
    memo = memo if memo is not None else memo_for(state)
    ledger = nether_ledger(state, memo)
    weight = 1.0
    from .nether_landing_scout import landing_gate_only

    if landing_gate_only(state):
        weight *= 0.1
        card_hit("C-1566", f"{goal_id}：摸门看到猪灵又没金甲，先在门边活动不深入")
    if in_nether(snapshot) and scan_due(state, memo, st=snapshot):
        weight *= 0.2
        card_hit("C-1520", f"{goal_id} 下界开局扫描未写台账，先压后出发")
    if goal_id == "find_fortress":
        if ledger["fortress"]:
            weight *= 3.0
            card_hit("C-1520", "台账已有要塞指纹，要塞线提权")
        else:
            weight *= 0.6
    elif goal_id == "obtain_blaze_rod":
        weight *= 1.6 if ledger["fortress"] else 0.5
    elif goal_id in ("find_bastion", "loot_bastion"):
        if not wearing_gold_armor(state):
            weight *= 0.05
            card_hit("C-1520", f"{goal_id} 无金甲不先去猪灵堡垒")
        else:
            weight *= 2.2 if ledger["bastion"] else 1.0
    elif goal_id == "explore_nether":
        weight *= 2.0 if len(ledger["biomes"]) >= 4 else 0.25
    elif goal_id == "distract_piglin":
        if wearing_gold_armor(state):
            weight *= 0.05
        elif state.count("gold_ingot"):
            weight *= 2.0
    elif goal_id == "obtain_crying_obsidian":
        weight *= 1.5 if state.count("gold_ingot") else 1.0
    if goal_id in ("find_fortress", "find_bastion", "explore_nether", "loot_bastion", "obtain_blaze_rod"):
        if (missing := _travel_floor_missing(state, snapshot)) and in_nether(snapshot):
            weight *= 0.05
            card_hit("C-1520", f"{goal_id} 下界出发底线未达标（{missing}），先回门补给")
    return weight


# ---------------------------------------------------------------- 回程路标

def trail_cells(memo: Any) -> list[tuple[int, int, int]]:
    return [cell for cell, _meta in memo.landmark_entries(TRAIL_KIND, dimension="the_nether")]


def note_nether_stance(state: Any) -> Optional[tuple[int, int, int]]:
    """每拍规划前把一个下界安全落脚点记进回程路标；约 8 格一个，返回新记的格子。"""
    st = state.st or {}
    if not in_nether(st) or st.get("ready") is False or st.get("alive") is False:
        return None
    if st.get("on_ground") is False or st.get("in_lava") or st.get("on_fire"):
        return None
    cell = _cell3(st.get("pos"))
    if cell is None:
        return None
    memo = memo_for(state)
    entries = memo.landmark_entries(TRAIL_KIND, dimension="the_nether")
    if any(math.dist(cell, existing) < TRAIL_DEDUPE for existing, _ in entries):
        return None
    door = door_cell(memo, cell)
    if door is not None and math.dist(cell, door) < TRAIL_STEP:
        return None  # 门边几步内不画路标，返程反走到门就够
    seq = 1 + max((int(meta.get("seq", 0) or 0) for _, meta in entries), default=0)
    if len(entries) >= TRAIL_MAX and entries:
        anchor = door if door is not None else cell
        farthest, _ = max(entries, key=lambda row: math.dist(row[0], anchor))
        memo.remove_landmarks([TRAIL_KIND], farthest, dimension="the_nether", radius=0.5)
    memo.record_landmark(TRAIL_KIND, cell, dimension="the_nether", meta={"seq": seq, "at": time.time()})
    return cell


def trail_step(memo: Any, origin: Any, door: Any) -> tuple[int, int, int] | None:
    """反走用的下一段路标：离当前位置最近、且确实朝门推进的已走过安全格。"""
    here, gate = _pos3(origin), _pos3(door)
    if here is None or gate is None:
        return None
    current = math.dist(here, gate)
    best: tuple[float, float, tuple[int, int, int]] | None = None
    for cell in trail_cells(memo):
        toward = math.dist(cell, gate)
        if toward > current - 2.0:
            continue  # 不朝门走的路标不采用
        hop = math.dist(here, cell)
        if hop < 1.0 or hop > 12.0:
            continue
        key = (hop, toward)
        if best is None or key < best[:2]:
            best = (hop, toward, cell)
    return best[2] if best is not None else None


# ---------------------------------------------------------------- 门核验时间

def note_door_verified(memo: Any, cell: Any, *, lit: bool, dimension: str = "the_nether",
                       now: Optional[float] = None) -> None:
    memo.record_landmark(DOOR_KIND, cell, dimension=dimension,
                         meta={"lit": bool(lit), "at": float(time.time() if now is None else now)})


def door_verified(memo: Any, cell: Any = None, *, dimension: str = "the_nether") -> dict[str, Any] | None:
    """最近一次门核验记录；重连/重生后先读它，不再重新找门。"""
    rows = memo.landmark_entries(DOOR_KIND, dimension=dimension)
    if not rows:
        return None
    if cell is None:
        return dict(rows[-1][1])
    nearest = min(rows, key=lambda row: math.dist(row[0], cell))
    return dict(nearest[1])


# ---------------------------------------------------------------- 下界死亡

def _remaining_corpse_s(death: Mapping[str, Any]) -> float:
    try:
        return max(0.0, 300.0 - float(death.get("loaded_s", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _corpse_is_worthwhile(death: Mapping[str, Any], origin: Any, door: Any, trail: Sequence[Any],
                          *, now: float | None = None) -> tuple[bool, str]:
    """下界尸体回收门槛：掉的是钻石镐或 ≥2 根烈焰棒、主世界门 48 格内、门另一侧有路标。"""
    if death.get("status") != "pending":
        return False, f"状态 {death.get('status')}"
    if now is not None and float(death.get("recovery_retry_at", 0.0) or 0.0) > now:
        return False, f"冷却中（剩 {float(death['recovery_retry_at']) - now:.0f}s）"
    if str(death.get("cause") or "") in ("fire",):
        return False, "火焰死亡"
    lost = death.get("lost_items") or {}
    if not isinstance(lost, Mapping):
        return False, "掉落清单缺失"
    precious = (any(name in ("diamond_pickaxe", "netherite_pickaxe") for name, count in lost.items() if count)
                or int(lost.get("blaze_rod", 0) or 0) >= LOOT_RODS)
    if not precious:
        return False, "没掉钻石镐或 2 根烈焰棒"
    here = _pos3(origin)
    if here is None or door is None or math.dist(here, tuple(door)) > CORPSE_DOOR_DIST:
        return False, f"主世界门不在 {CORPSE_DOOR_DIST:g} 格内"
    if not trail:
        return False, "门另一侧没有回程路标"
    if _remaining_corpse_s(death) < CORPSE_TRANSIT_S + CORPSE_APPROACH_RESERVE_S:
        return False, "剩余加载时间不够过门加接近"
    return True, ""


def nether_corpse_decision(state: Any, memo: Any = None, *, st: Mapping[str, Any] | None = None,
                           origin: Any = None, now: float | None = None) -> dict[str, Any] | None:
    """主世界视角下对下界死亡台账的处置决定：recover / defer / abandon / None（没有待处理）。"""
    snapshot = st if st is not None else (state.st or {})
    if in_nether(snapshot):
        return None  # 人在下界时由现有本维度捡尸链路处理
    memo = memo if memo is not None else memo_for(state)
    deaths = [death for death in memo.death_ledger(dimension="the_nether") if death.get("status") == "pending"]
    if not deaths:
        return None
    here = origin if origin is not None else snapshot.get("pos")
    # 门槛里的「门」是主世界这一侧的门：下界门坐标与主世界坐标不按 1:8 缩放，不能混用。
    doors = memo.active_portals(dimension="overworld")
    door = min(doors, key=lambda cell: math.dist(here, cell)) if (doors and _pos3(here) is not None) else None
    trail = trail_cells(memo)
    clock = time.monotonic() if now is None else float(now)
    first_why = ""
    for death in deaths:
        ok, why = _corpse_is_worthwhile(death, here, door, trail, now=clock)
        if ok:
            return {"action": "recover", "id": death["id"], "remaining_s": _remaining_corpse_s(death),
                    "door": door, "reason": ""}
        first_why = first_why or f"下界死亡 #{death['id']}：{why}"
        if why.startswith("冷却中"):
            return {"action": "defer", "id": death["id"], "reason": f"下界死亡 #{death['id']} {why}"}
    return {"action": "abandon", "ids": [death["id"] for death in deaths], "reason": first_why}


def review_nether_corpses(state: Any, memo: Any = None, *, st: Mapping[str, Any] | None = None,
                          origin: Any = None) -> dict[str, Any] | None:
    """把下界死亡按门槛处置：不划算的立刻放弃，划算的记回捡窗口。

    只在主世界调用。返回 `nether_corpse_decision` 的结果（测试与日志用）。
    """
    decision = nether_corpse_decision(state, memo, st=st, origin=origin)
    if decision is None:
        return None
    memo = memo if memo is not None else memo_for(state)
    now = time.monotonic()
    if decision["action"] == "abandon":
        for death_id in decision["ids"]:
            memo.defer_corpse_recovery("the_nether", death_id, decision["reason"], now=now, cooldown_s=3600.0)
            memo.abandon_corpse_approach("the_nether", death_id, cutoff=0.0, deadline_reached=True)
        card_hit("C-1520", f"下界尸体放弃回收：{decision['reason']}")
    elif decision["action"] == "recover":
        memo.defer_corpse_recovery("the_nether", decision["id"],
                                   "下界尸体回捡窗口，60 秒内不重复过门", now=now, cooldown_s=60.0)
        card_hit("C-1520", f"下界尸体 #{decision['id']} 值得回捡：掉钻石镐/烈焰棒且主世界门在 48 格内")
    return decision


# ---------------------------------------------------------------- 门边开局扫描

@register
class NetherOpening(Skill):
    name = "nether_opening"
    goal = "nether:opening"
    description = "进下界后在门边碉堡大范围扫要塞/堡垒/资源指纹并写台账"
    verified = "offline"

    params = {"radius": Param(int, "扫描半径", default=NETHER_SCAN_RADIUS, min=NETHER_SCAN_MIN, max=NETHER_SCAN_MAX)}

    @classmethod
    def blocked(cls, state) -> str:
        st = state.st or {}
        if not state.ready:
            return "世界尚未就绪，无法扫描下界开局"
        if not in_nether(st):
            return "只在下界做开局扫描"
        if st.get("alive") is False:
            return "角色已死亡，无法扫描下界开局"
        memo = memo_for(state)
        if scan_recorded(memo):
            return "本局下界开局扫描已完成"
        camp = memo.get_camp(dimension="the_nether")
        if not isinstance(camp, Mapping) or int(camp.get("shelter_tier", 0) or 0) < 1:
            return "先在门边建好防恶魂碉堡再大范围扫描"
        return ""

    def run(self, ex, state):
        st = state.refresh_status(ex.client, max_age_s=0)
        if not in_nether(st) or st.get("ready") is False:
            raise Replan("下界开局扫描时维度或世界就绪状态已变化")
        if st.get("on_ground") is False or float(st.get("health", 20) or 0) < 8:
            raise Replan("下界开局扫描需站在安全承重格且血量充足")
        radius = int(self.args["radius"])
        origin = _cell3(st.get("pos"))
        if origin is None:
            raise Replan("下界开局扫描缺少可靠站位坐标")
        types = sorted(set((*FORTRESS_BLOCKS, *BASTION_BLOCKS, *RESOURCE_BLOCKS)))
        try:
            found = ex.client.find_blocks(types=types, radius=radius, limit=NETHER_SCAN_LIMIT)
        except ApiError as exc:
            if exc.code in ("not_ready", "not_loaded"):
                raise Replan("下界扫描时区块未加载，稍后重试") from exc
            raise
        hits = _normalized_hits(found)
        memo = memo_for(state)
        voxel_cache_for(state).ingest_find_blocks({"blocks": hits}, dimension="the_nether", client=ex.client)
        memo.ingest_find_blocks(found if hits else {"blocks": hits}, dimension="the_nether", origin=st.get("pos"))
        # 指纹即使被分类层吞掉，也要留下可在台账里排序的锚点。
        for name, kind in ((*((block, "nether_fortress") for block in FORTRESS_BLOCKS),
                            *((block, "bastion_remnant") for block in BASTION_BLOCKS))):
            for row in hits:
                if bare(row.get("name")).strip().lower() == name:
                    memo.record_landmark(kind, row["pos"], dimension="the_nether",
                                         meta={"block": name, "fingerprint": True, "scan_radius": radius})
        memo.record_landmark(SCAN_KIND, origin, dimension="the_nether",
                             meta={"radius": radius, "count": len(hits)})
        card_hit("C-1520", f"下界门边大范围扫描完成，记 {len(hits)} 条要塞/堡垒/资源指纹")
        yield rec("scan", {"radius": radius, "blocks": len(hits)}, purpose="nether_opening_scan")

    def verify_done(self, state, before_counts=None) -> str:
        return "" if scan_recorded(memo_for(state)) else "尚未写放下界开局扫描台账"
