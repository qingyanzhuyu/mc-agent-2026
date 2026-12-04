"""有界选择可见岸位并验证单次渔获。"""
from __future__ import annotations

from collections.abc import Generator
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import Skill, failure, rec
from .combat_control import hostile_near
from .field import scan_blocks
from .items import AIR, bare
from .observations import CachedTerrain
from .recipes import craft_recipe
from .registry import register
from .sightline import block_center, eye_pos, ray_clear_to_point
from .surface_return import is_underground
from .survival import (
    _FISH_PROGRESS, _PLANKS, _above, _approach, _block, _center, _fresh_inventory,
    _has_progress, _on_ground, _require_ready, _site_missing, _stand_for,
)
from .survival_farm import _craft_planks_from_logs, _place_local_table
from .voxel_cache import voxel_cache_for
from .workstations import reclaim_field_station


_EDIBLE_FISH = frozenset({"cod", "salmon", "tropical_fish"})
_FISH = _EDIBLE_FISH | {"pufferfish"}
_ROD = "fishing_rod"
FISH_WATER_RADIUS = 16
_CAST_REACH = 6
_CAST_TIMEOUT_MS = 45_000


class FishFoodUnavailable(Replan):
    """本轮钓鱼无可核实的补粮收益，调用者可改试其他食物来源。"""


def can_fish_for_food(state: State) -> bool:
    """只看现有背包，不探查钓点或工作台。"""
    return state.count(_ROD) > 0 or (state.count("string") >= 2 and state.count("stick") >= 3)


def _open_water_surface(ex, pos):
    """从水面起只证明可见的八格没有遮挡，真实天空判定待探针。"""
    return _block(ex, pos) == "water" and all(_block(ex, _above(pos, n)) in AIR for n in range(1, 9))


def _cast_clear(ex, stand, pos):
    """静态短视线作为可抛门槛，浮漂弹道由服务端决定。"""
    return ray_clear_to_point(ex, eye_pos(stand), _above(_center(pos), 0.95), target_cell=pos)


def _cast_stand(ex, status, pos):
    if _open_water_surface(ex, pos):
        return _stand_for(
            ex, status, block_center(pos), reach=_CAST_REACH,
            clear=lambda point: _cast_clear(ex, {"pos": point, "sneaking": status.get("sneaking")}, pos),
        )
    return None


def cast_water_seen(terrain, status, after=float("-inf")):
    if not _on_ground(status):
        return False
    return any(_cast_stand(terrain, status, pos) is not None for pos in terrain.cache.observed_positions(
        ("water",), dimension=terrain.dimension, origin=status["pos"], radius=FISH_WATER_RADIUS, after=after,
    ))


def cached_cast_water_seen(state, status):
    """用已有体素观测核对近场岸位与水面，不在规划时发请求。"""
    return cast_water_seen(CachedTerrain(voxel_cache_for(state), status.get("dimension") or "overworld"), status)


def _cast_site(ex, state):
    scan = scan_blocks(ex, state, "water", radius=FISH_WATER_RADIUS, limit=10)
    if scan.get("ready") is False:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描水域")
    candidates = scan["blocks"]
    status = state.refresh_status(ex.client, max_age_s=0)
    _require_ready(status)
    for row in candidates:
        pos = tuple(row["pos"])
        if (stand := _cast_stand(ex, status, pos)) is not None:
            return pos, stand, status
    raise _site_missing("未观察到有安全岸位且水面上方无遮挡的钓点",
                        "reachable_open_water", FISH_WATER_RADIUS, 10, wake="site_seen")


def _caught_fish(receipt, species):
    """§4.5 只列字段名。字符串或一个明确的物品对象均独立要求后验。"""
    caught = receipt.get("caught")
    if isinstance(caught, dict):
        caught = caught.get("name") or caught.get("item")
    return bare(caught) if isinstance(caught, str) and bare(caught) in species else None


def _stop_active_fishing(ex, state):
    """阻塞抛收已结束时无需额外动作，只清仍可观察到的钓鱼使用态。"""
    try:
        status = state.refresh_status(ex.client, max_age_s=0)
        if bare((status.get("using_item") or {}).get("name")) == _ROD:
            ex.stop()
    except ApiError:
        pass  # 保留原始回执错误或抢占语义。


def fish_for_food(ex: Executor, state: State, *, deadline: float) -> Generator[dict, None, dict]:
    """按 monotonic 截止时间抛收，返回实收的 caught 和正整数 gained。

    FishFoodUnavailable、无岸位/工作台的 EnvBlocked 和 LocalMoveMiss 可改试其他食源；
    安全抢占、动作中断和世界状态失效由调用者上交。
    """
    return (yield from _fish(ex, state, food_deadline=deadline))


def _fish(ex: Executor, state: State, *, food_deadline: float | None = None) -> Generator[dict, None, dict]:
    for_food = food_deadline is not None
    unavailable = FishFoodUnavailable if for_food else Replan
    species = _EDIBLE_FISH if for_food else _FISH
    epoch = ex._preempt_epoch if for_food else None

    def check_preemption():
        if for_food and (ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan("补粮钓鱼被安全层抢占")
        if for_food and hostile_near(state.snapshot()):
            raise Replan("近敌逼近，停止补粮钓鱼")

    def cast_timeout_ms() -> int:
        if food_deadline is None:
            return _CAST_TIMEOUT_MS
        check_preemption()
        timeout = int(min(_CAST_TIMEOUT_MS, (food_deadline - monotonic()) * 1000))
        if timeout <= 0:
            raise FishFoodUnavailable("补粮钓鱼已用完本轮预算")
        return timeout

    def check_craft_request():
        cast_timeout_ms()

    def cast():
        check_preemption()
        if for_food:
            card_hit("C-701", "在已核实安全岸位抛竿补粮")
        return ex.client.use_item(_ROD, target={"pos": list(pos)}, timeout_ms=timeout_ms, stop_on=("hurt", "death"))

    cast_timeout_ms()
    _fresh_inventory(ex, state)
    if not state.count(_ROD):
        if not can_fish_for_food(state):
            raise unavailable("缺钓竿，请补齐 2 根线和 3 根木棍再到工作台制作")
        _cast_site(ex, state)
        cast_timeout_ms()
        if not for_food:
            crafted = yield from craft_recipe(ex, state, _ROD, goal_qty=1)
            if crafted["gained"] > 0:
                card_hit('C-791', '拿到线后合弓射箭或合竿钓鱼')
        else:
            try:
                yield from craft_recipe(ex, state, _ROD, goal_qty=1, check_request=check_craft_request)
            except EnvBlocked as exc:
                if exc.missing_predicate != "station_ready:crafting_table":
                    raise
                check_craft_request()
                if not state.count("crafting_table"):
                    yield from _craft_planks_from_logs(ex, state, 4)
                    if sum(state.count(plank) for plank in _PLANKS) < 4:
                        raise
                    yield from craft_recipe(ex, state, "crafting_table", goal_qty=1, check_request=check_craft_request)
                check_craft_request()
                table, placed = yield from _place_local_table(ex, state)
                yield from craft_recipe(ex, state, _ROD, goal_qty=1, table_pos=table, check_request=check_craft_request)
                if monotonic() < food_deadline:
                    yield from reclaim_field_station(ex, state, "crafting_table", table, newly_placed=placed)
        cast_timeout_ms()
    pos, stand, status = _cast_site(ex, state)
    cast_timeout_ms()
    fresh = yield from _approach(ex, state, status, stand, block_center(pos), reach=_CAST_REACH)
    if not _open_water_surface(ex, pos) or not _cast_clear(ex, fresh, pos):
        raise unavailable("抛竿前复读水面已变化，请换钓点")
    _fresh_inventory(ex, state)
    if not state.count(_ROD):
        raise unavailable("抛竿前复读背包未见钓竿")
    before = {name: state.count(name) for name in species}
    timeout_ms = cast_timeout_ms()
    try:
        # §4.5 / §8 1.3.2：没钓到时服务端已抛竿并满时等待返回 timeout；retries=0 避免单步重复抛满 3×45s。
        result = ex.act("use_item", cast, retries=0)
        yield rec("use_item", result, item=_ROD, pos=pos)
        if for_food:
            check_preemption()
            if cause := result.get("interrupted_by"):
                raise Replan(f"补粮钓鱼被中断：{cause}") from ApiError("interrupted", str(cause), {"cause": cause})
            if result.get("dimension_changed"):
                raise Replan("补粮钓鱼期间切换维度")
        after = state.refresh_status(ex.client, max_age_s=0)
        _fresh_inventory(ex, state)
        if not _on_ground(after) or after.get("dimension") != fresh.get("dimension"):
            raise Replan("收竿后未确认安全岸位，请先恢复安全")
        check_preemption()
        caught = _caught_fish(result, species)
        if caught is None:
            raise unavailable("此竿未确认钓到可食用的鱼" if for_food else "此竿未确认钓到可计分的鱼，请换钓点或择机再试")
        completed = not for_food and _has_progress(ex, _FISH_PROGRESS)
        added = state.count(caught) - before[caught]
        if added <= 0 and not completed:
            raise unavailable("回执中的食用鱼未获入包差量" if for_food else "钓竿回执中的鱼未获入包差量或服务器进度证实")
    except GeneratorExit:
        _stop_active_fishing(ex, state)
        raise
    except Replan as exc:
        _stop_active_fishing(ex, state)
        code, extra = failure(exc)
        if for_food and (
            "抢占" in str(exc) or ex._preempt_epoch != epoch or extra.get("dimension_changed")
            or extra.get("interrupted_by") or extra.get("cause") in ("hurt", "death", "stop", "server_changed")
        ):
            raise
        if for_food and code in ("timeout", "cannot_use"):
            yield rec("use_item", item=_ROD, pos=pos, error_code=code, error=extra)
        if code == "timeout":
            raise unavailable(
                f"钓鱼超时未钓到（timeout，casts={extra.get('casts')}，"
                f"false_bites={extra.get('false_bites')}，in_water={extra.get('in_water')}），请换开阔自然水域"
            ) from exc
        if code == "cannot_use":
            raise unavailable("钓鱼首竿未生成浮标（cannot_use），请换无遮挡岸位重试") from exc
        if code == "interrupted":
            raise Replan(
                f"钓鱼被中断（interrupted，cause={extra.get('cause')}，casts={extra.get('casts')}）"
            ) from exc
        raise
    outcome = {"caught": caught, "gained": added}
    if not for_food:
        outcome["advancement_confirmed"] = completed
    telemetry = {key: result[key] for key in ("casts", "false_bites", "wait_ms") if key in result}
    yield rec("verify_fish", outcome, **telemetry)
    return outcome


@register
class CatchFish(Skill):
    name = "catch_fish"
    goal = "goal:fishy_business"
    description = "在安全水边抛收一竿并核对四种鱼之一"
    verified = "live"

    @classmethod
    def blocked(cls, state):
        status = state.snapshot()
        if status.get("ready") is False:
            return "世界正在加载区块和实体（ready=false），请稍候"
        if not can_fish_for_food(state):
            return "先备钓竿，或 2 根线和 3 根木棍"
        if is_underground(state) and not cached_cast_water_seen(state, status):
            card_hit("C-700", "已有钓竿或原料，但矿道内未确认可抛竿水面，拦截钓鱼技能")
            return "身处地下矿道，附近未确认有安全岸位的露天水域"
        return ""

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        if state.count(_ROD):
            return ((_ROD, 1, "borrow"),)
        return (("string", 2, "consume"), ("stick", 3, "consume"))

    def run(self, ex, state):
        if _has_progress(ex, _FISH_PROGRESS):
            return
        yield from _fish(ex, state)
