"""T1 的 Minecraft 击杀、挡箭及射击技能，均等待服务端进度证据。"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .combat_materials import (
    ROCKET, SWORDS, MaterialPlan, blocked_loadout, carried_sword, prepare_loadout, ranged_plan, shield_plan,
)
from .combat_scene import (
    DEFLECT, KILL_MOB, MIN_COMBAT_HEALTH, OL_BETSY, SHOOT_ARROW, SKELETONS, SOLO_HUNT_CLEARANCE, SOLO_HUNT_DISTANCE,
    SOLO_HUNT_MIN_DISTANCE, SOLO_HUNT_MOBS, SOLO_HUNT_SCAN_RADIUS,
    CrowdAmbush, check_after_action, check_solo_hunt, completed, confirm_progress, find_encounter, gate_reason,
    has_open_field_kit, interrupted, night_hunt_opener, prepared_scene, refresh_encounter, select_encounter, stop_activity,
    UnsupportedCombatStart, solo_hunt_area_clear, solo_hunt_health,
)
from .day_hunt import STRONG_SWORDS, SpiderApproachMiss, living, overworld_day
from .encounter import combat_melee, dump_water_crowd_control, pillar_up, shoot_projectile
from .field import SOLID_SURFACE_STANCE, _cell, _position, collect_drops, equip_item, move_local, scan_blocks
from .first_hunt import first_hunt, first_hunt_hint, first_hunt_weapon
from .items import bare, total_placeable
from .observations import refresh_inventory as _fresh_inventory
from .registry import register
from .string_gather import collect_day_spider_drops, fight_day_spider

_CRITERIA = Path(__file__).resolve().parents[3] / "docs" / "99-原始记录" / "criteria-1.21.11.json"
_DROPS = ("string", "bone", "arrow", "tipped_arrow", "spectral_arrow", "rotten_flesh")
_BACKSTOPS = ("stone", "cobblestone", "deepslate", "stone_bricks", "obsidian")
_PREFERRED_HUNT_MOBS = frozenset(("spider", "zombie"))
_SECONDARY_MELEE_MOBS = frozenset(("husk", "drowned", "slime", "silverfish", "endermite", "zombified_piglin"))
_HUNT_DISTANCE = 10
_HUNT_ISOLATION = 6.0
_SHIELD_KNOCKBACK_LIMIT = 2.5
_DEFLECT_HINT_RADIUS = 24  # API §3.1 nearest_hostile range; run verifies a closer encounter.


@lru_cache(maxsize=1)
def _kill_criteria():
    """从 Java 1.21.11 kill_a_mob 的实体谓词派生，不在运行时猜名单。"""
    with _CRITERIA.open(encoding="utf-8") as source:
        advancement = json.load(source)["items"]["adventure/kill_a_mob"]
    return frozenset(
        bare(entry["predicate"]["type"])
        for name in advancement["requirements"][0]
        for entry in advancement["criteria"][name]["conditions"]["entity"]
        if entry["condition"] == "minecraft:entity_properties" and entry["entity"] == "this"
    )


def _allowed_vanilla_hostiles():
    try:
        return _kill_criteria()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Replan("无法加载 1.21.11 击杀判据，需复核仓库中的规则数据") from exc


class _HuntTargetParam(Param):
    """保留 minecraft: 别名，菜单只列一份判据中的名字。"""

    def check(self, name, value):
        if errors := super().check(name, value):
            return errors
        target = bare(value)
        if target == "any":
            return []
        try:
            if target in _allowed_vanilla_hostiles():
                return []
        except Replan as exc:
            return [f"{name}: {exc}"]
        return [f"{name} 必须是 any 或菜单列出的 1.21.11 敌怪名；收到 {value!r}"]

    def describe(self, name):
        # blocked() 已确认判据可读。
        targets = "|".join(("any", *sorted(_allowed_vanilla_hostiles())))
        return f"{name}: {targets} = {self.default!r}（可加 minecraft: 前缀）"


def _hostile(entity):
    if entity.get("type") != "hostile":
        return False
    health = entity.get("health")
    return health is None or (type(health) in (float, int) and health > 0)


def _shield_source(entity):
    return _hostile(entity) and bare(entity.get("name")) in SKELETONS


def _hunt_rank(entity, origin_pos):
    """主动打怪优先级：落单蜘蛛/僵尸 > 其余低威胁近战 > 其他敌怪，同类按距离升序。"""
    name = bare(entity.get("name"))
    tier = 0 if name in _PREFERRED_HUNT_MOBS else (1 if name in _SECONDARY_MELEE_MOBS else 2)
    return (tier, math.dist(_position(entity["pos"]), origin_pos))


def _hunt_scene_options(state, requested, allowed, *, first_kill=False):
    candidates = allowed - {"creeper"} if requested == "any" else {requested}
    return dict(
        predicate=lambda entity: bare(entity.get("name")) in candidates and (
            _hostile(entity) or (overworld_day(state.st) and bare(entity.get("name")) == "spider" and living(entity))
        ),
        day_hunt=True,
        max_distance=_HUNT_DISTANCE, rank_key=_hunt_rank, target_isolation_radius=_HUNT_ISOLATION,
        max_pack_size=3, allow_open_field_mobs=_PREFERRED_HUNT_MOBS if has_open_field_kit(state) else (),
        allow_solo_hunt=first_kill and carried_sword(state) in SWORDS[:-2],
    )


def solo_hunt_seen(state, status, *, night_only=False, max_distance=SOLO_HUNT_DISTANCE, requested="any"):
    """Nominate from status and veto known crowds; the skill proves isolation and footing live."""
    if (not night_only and KILL_MOB in state.completed_advancements) or state.is_in_sealed_shelter():
        return False
    hostile = status.get("nearest_hostile") or {}
    name = bare(hostile.get("name"))
    opener = night_only and night_hunt_opener(state, status, name)
    if (requested not in ("any", name) or (night_only and not opener)
            or (name not in SOLO_HUNT_MOBS and not opener)
            or gate_reason(state, status, min_health=solo_hunt_health(state))
            or carried_sword(state) not in SWORDS[:-2]):
        return False
    distance = hostile.get("dist")
    if (type(distance) not in (int, float) or not SOLO_HUNT_MIN_DISTANCE <= distance <= max_distance
            or not status.get("pos") or type(hostile.get("id")) is not int):
        return False
    scan = next((scan for scan in state.recent_entity_observations(after=monotonic() - 3)
                 if not scan.types or "hostile" in scan.types), None)
    if scan is None:
        return True  # §3.1 hint only; no action until the complete §3.5 scan and terrain check.
    target = next((row for row in scan.rows
                   if row["id"] == hostile["id"] and _hostile(row) and bare(row.get("name")) == name), None)
    if target is None:
        if any(_hostile(row) and math.dist(row["pos"], status["pos"]) <= SOLO_HUNT_CLEARANCE
               for row in scan.rows):
            return False
        return math.dist(scan.origin, status["pos"]) + distance >= scan.radius
    return solo_hunt_area_clear(scan.rows, status["pos"], target)


def hunt_encounter_seen(terrain, state, status, scan, requested, *, first_kill=False, solo_range=None):
    """A species-only or truncated sighting cannot prove that a target is isolated."""
    if gate_reason(state, status, min_health=_hunt_start_health(state, status)):
        return False
    if math.dist(scan.origin, status["pos"]) + _HUNT_ISOLATION >= scan.radius:
        return False
    options = _hunt_scene_options(state, requested, _allowed_vanilla_hostiles(), first_kill=first_kill)
    if (scan.types and "hostile" not in scan.types) or (
        math.dist(scan.origin, status["pos"]) + SOLO_HUNT_DISTANCE + SOLO_HUNT_CLEARANCE > scan.radius
    ):
        options["allow_solo_hunt"] = False
    if solo_range is not None:
        if not options["allow_solo_hunt"] or KILL_MOB in state.completed_advancements:
            return False
        options.update(solo_only=True, max_distance=solo_range)
        scene, _ = find_encounter(terrain, state, status, scan.rows, **options)
        return scene is not None
    eligible = options["predicate"]
    # Only consider targets whose 8-block pack neighborhood was wholly observed.
    options["predicate"] = lambda entity: (
        eligible(entity) and math.dist(scan.origin, entity["pos"]) + 8 < scan.radius
    )
    scene, _ = find_encounter(terrain, state, status, scan.rows, **options)
    return scene is not None


def _hunt_start_health(state, status):
    if carried_sword(state) in STRONG_SWORDS:
        return 12 if overworld_day(status) else solo_hunt_health(state)
    return MIN_COMBAT_HEALTH


def _ready_ranged_plan(state):
    plan = ranged_plan(state, crossbow_only=False)
    if plan is None or plan.crafts or blocked_loadout(state, plan):
        return None
    return plan


def _defend_crowd_and_engage(ex, state, scene, crowd):
    """交战中被 2 只以上近战怪贴脸：优先垫 3 格高柱或倒水，再转 /control(hit) 或 /shoot。"""
    target = next((e for e in crowd if scene.target and e["id"] == scene.target["id"]), crowd[0])
    elevated = yield from pillar_up(ex, state, height=3)
    if elevated:
        yield rec("combat_crowd_defense", {"method": "pillar_up", "crowd": len(crowd)})
        st = state.refresh_status(ex.client, max_age_s=0)
        ppos, tpos = _position(st.get("pos")), _position(target["pos"])
        horiz = math.hypot(ppos[0] - tpos[0], ppos[2] - tpos[2])
        rplan = _ready_ranged_plan(state)
        if rplan is not None and horiz > 3.5:
            try:
                return (yield from shoot_projectile(
                    ex, state, entity=target, weapon=rplan.weapon, retreat_pos=None, max_distance=16, elevated_ok=True))
            finally:
                stop_activity(ex, state, items=("bow", "crossbow"))
        return (yield from combat_melee(ex, state, target, retreat_pos=None, timeout_ms=3000, radius=6, tactic="bunker_hit"))

    if state.count("water_bucket") >= 1:
        dumped = yield from dump_water_crowd_control(ex, state)
        if dumped:
            yield rec("combat_crowd_defense", {"method": "water_bucket", "crowd": len(crowd)})
            rplan = _ready_ranged_plan(state)
            if rplan is not None:
                try:
                    return (yield from shoot_projectile(
                        ex, state, entity=target, weapon=rplan.weapon,
                        retreat_pos=scene.retreat, max_distance=16, elevated_ok=True))
                finally:
                    stop_activity(ex, state, items=("bow", "crossbow"))
            try:
                return (yield from combat_melee(
                    ex, state, target, retreat_pos=scene.retreat, timeout_ms=3000, radius=6, tactic="kite"))
            finally:
                stop_activity(ex, state, busy="attack")

    raise Replan("交战时被 2 只以上近战怪贴脸且无法垫起 3 格高柱或倒水，立即撤离")


def _melee_with_stop(ex, state, scene, *, tactic: str):
    """执行近战追击并在结束时停止攻击姿态、复核状态。"""
    guard = None
    if scene.solo_hunt:
        if scene.strict_solo:
            card_hit("C-1617", "近场首杀完成隔离与退路复核，原地挥击不自动追怪")
        if scene.night_opener:
            card_hit("C-1234", "首镐后夜间确认落单目标、同高接战与退路，执行有界迎击")
        else:
            card_hit("C-510", "首次怪物猎人：同高短退路已确认，无掩体迎击落单近战怪")
        scope = state.world_scope()

        def guard(target, *, status=None, entities=None):
            if state.world_scope() != scope:
                raise Replan("开阔地交战期间世界已变化")
            return check_solo_hunt(ex, state, target, status=status, entities=entities,
                                   day_hunt=scene.day_hunt, strict_solo=scene.strict_solo)

    try:
        evidence = yield from combat_melee(
            ex, state, scene.target, retreat_pos=scene.retreat, timeout_ms=3000,
            radius=scene.max_distance if scene.strict_solo else 10,
            tactic="direct" if scene.strict_solo else tactic, land_control=not scene.strict_solo,
            guard=guard, guard_radius=SOLO_HUNT_SCAN_RADIUS if guard else 0)
    finally:
        stop_activity(ex, state, busy="attack")
    check_after_action(ex, state, scene, stay=False, allow_minor_hurt=True)
    return evidence


class HuntStanceBlocked(EnvBlocked):
    """All hunt targets depend on the same supported starting stance."""

    def __init__(self, error: UnsupportedCombatStart) -> None:
        self.dimension = error.dimension
        self.cell = error.cell
        self.observed_at = error.observed_at
        super().__init__(
            str(error), missing_predicate=SOLID_SURFACE_STANCE,
            searched_volume=f"{self.dimension} 脚格 {self.cell} 的碰撞箱承重面",
            wake_on="cell_or_inventory_changed",
        )


@register
class HuntMob(Skill):
    name = "hunt_mob"
    description = "击杀合法敌对生物，或指定种类采集战斗掉落"
    goal = "acq:combat:{target}:{drop}"
    verified = "live"
    params = {
        "target": _HuntTargetParam(str, default="any"),
        "drop": Param(str, "需要的掉落物类型，none 为只击杀", default="none", choices=("none", *_DROPS)),
        "solo_only": Param(bool, "仅核对首次进度的安全开阔地机会", default=False, internal=True),
        "solo_range": Param(int, "落单首杀的最远接战距离", default=SOLO_HUNT_DISTANCE,
                            min=4, max=SOLO_HUNT_DISTANCE, internal=True),
        "guarded_only": Param(bool, "只尝试原地短距首杀", default=False, internal=True),
        "count": Param(int, "掉落物最终持有量下限", default=1, min=1, max=16),
    }

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        if not first_hunt_hint(state, st):
            reason = gate_reason(state, st, min_health=_hunt_start_health(state, st))
            if reason or not carried_sword(state):
                return reason or "背包没有近战剑"
        try:
            _allowed_vanilla_hostiles()
        except Replan as exc:
            return str(exc)
        return ""

    def can_start(self, state):
        st = state.snapshot()
        if self.args["drop"] == "none" and not self.args["solo_only"]:
            if first_hunt_hint(state, st, bare(self.args["target"])):
                return True
        return (not self.args["guarded_only"] and bool(carried_sword(state))
                and not gate_reason(state, st, min_health=_hunt_start_health(state, st)))

    @classmethod
    def material_plan(cls, args: dict, state) -> MaterialPlan:
        drop = args.get("drop", "none")
        if drop != "none" and state.count(drop) >= args.get("count", 1):
            return ()
        weapon = first_hunt_weapon(state) if drop == "none" and not args.get("solo_only") else carried_sword(state)
        return ((weapon, 1, "borrow"),) if weapon is not None else ()

    def run(self, ex, state):
        drop, quantity = self.args["drop"], self.args["count"]
        initial = completed(ex) if drop == "none" else set()
        if bare(KILL_MOB) in initial:
            return
        _fresh_inventory(ex, state)
        if drop != "none" and state.count(drop) >= quantity:
            return
        allowed = _allowed_vanilla_hostiles()
        requested = bare(self.args["target"])
        if requested != "any" and requested not in allowed:
            raise Replan(f"{requested} 不属于 1.21.11 击杀判据")
        if drop == "none" and not self.args["solo_only"] and (yield from first_hunt(ex, state, requested)):
            yield from confirm_progress(ex, (KILL_MOB,), KILL_MOB, initial=initial)
            return
        if self.args["guarded_only"]:
            raise Replan("未确认可安全原地接战的单只敌怪")
        sword = carried_sword(state)
        if sword is None:
            raise Replan("击杀前需要背包有一把近战剑")
        solo_only = self.args["solo_only"]
        st = state.snapshot()
        if drop == "none" and not solo_only and solo_hunt_seen(state, st, requested=requested):
            requested = bare(st["nearest_hostile"]["name"])
            solo_only = True
        options = _hunt_scene_options(state, requested, allowed, first_kill=drop == "none")
        if solo_only:
            options.update(solo_only=True, max_distance=self.args["solo_range"])
            if not options["allow_solo_hunt"]:
                raise Replan("首次猎怪需要石剑或更高等级的剑")
        eligible = options["predicate"]
        excluded = set()
        options["predicate"] = lambda row: row["id"] not in excluded and eligible(row)
        before = {name: state.count(name) for name in _DROPS}
        spider_fought = False
        while True:
            try:
                scene = select_encounter(
                    ex, state, description="有安全退路的落单目标敌对生物",
                    missing=f"safe_hostile:{requested}", wake_on="entity_seen", check_start_support=True, **options,
                )
            except UnsupportedCombatStart as exc:
                card_hit("C-206", "猎怪开战前确认站位无安全承重，挂起")
                raise HuntStanceBlocked(exc) from exc
            if not (scene.day_hunt and bare(scene.target["name"]) == "spider" and sword in STRONG_SWORDS):
                break
            try:
                scene, receipt = yield from fight_day_spider(ex, state, scene, sword)
            except SpiderApproachMiss:
                excluded.add(scene.target["id"])
                if len(excluded) >= 3:
                    raise
                continue
            evidence = {"receipt": receipt, "tactic": "day_spider"}
            spider_fought = True
            _fresh_inventory(ex, state)
            break
        try:
            crowd_defended = False
            if not spider_fought:
                yield from equip_item(ex, state, sword)
                offhand_name = bare(((state.inventory or {}).get("offhand") or {}).get("name"))
                if state.count("shield") >= 1 and offhand_name not in ("shield", "totem_of_undying"):
                    yield from equip_item(ex, state, "shield", slot="off-hand")
                try:
                    scene = refresh_encounter(ex, state, scene)
                except CrowdAmbush as ambush:
                    crowd_defended = True
                    evidence = yield from _defend_crowd_and_engage(ex, state, scene, ambush.crowd)
                if not crowd_defended:
                    if scene.strict_solo:
                        pos = scene.target["pos"]
                        if math.dist(scene.origin["pos"], pos) > 3:
                            card_hit("C-1617", "实扫确认落单与同高退路，短程接近首杀目标")
                            yield from move_local(ex, state, pos, rng=2, max_distance=scene.max_distance,
                                                  stop_on=("hurt", "death"))
                            scene = refresh_encounter(ex, state, scene, approached=True)
                    if (scene.open_field and not scene.solo_hunt and bare(scene.target.get("name")) == "zombie"
                            and state.count("shield") < 1 and total_placeable(state) >= 3
                            and (yield from pillar_up(ex, state, height=3))):
                        crowd_defended = True
                        evidence = yield from combat_melee(
                            ex, state, scene.target, retreat_pos=None, timeout_ms=3000, radius=6, tactic="bunker_hit")
                    else:
                        evidence = yield from _melee_with_stop(
                            ex, state, scene, tactic="kite" if scene.open_field else "auto")
            if crowd_defended:
                after_st = state.refresh_status(ex.client, max_age_s=0)
                if after_st.get("alive") is not True or after_st.get("dimension") != scene.origin["dimension"]:
                    raise Replan("1vN 防守交战后角色未存活或已切换维度")
            receipt = evidence.get("receipt") or {}
            yield rec("combat_kill_receipt", None, killed=receipt.get("killed", receipt.get("fired")),
                      entity=bare(scene.target["name"]), tactic=evidence.get("tactic"))
            gained = {name: state.count(name) - count for name, count in before.items()
                      if state.count(name) > count}
            yield rec("combat_drops", gained, source="attack_inventory_delta")
            if drop == "none":
                progress_check = None if crowd_defended or spider_fought else (
                    lambda: check_after_action(ex, state, scene, stay=False, allow_minor_hurt=True)
                )
                yield from confirm_progress(ex, (KILL_MOB,), KILL_MOB, initial=initial, check=progress_check)
            elif state.count(drop) < quantity:
                if spider_fought and drop == "string":
                    gained = yield from collect_day_spider_drops(ex, state, scene.target["id"], quantity)
                else:
                    gained = yield from collect_drops(ex, state, drop, count=quantity - state.count(drop),
                                                      radius=4, max_targets=1)
                yield rec("combat_drops", {drop: gained}, source="local_pickup_inventory_delta")
        except (ApiError, Replan) as exc:
            yield from interrupted(ex, state, scene, exc)
            raise
        if drop == "rotten_flesh":
            if state.count(drop) < quantity:
                card_hit("C-969", "猎僵尸未确认腐肉入包，退避后再尝试")
                raise EnvBlocked("未拾到足量腐肉", missing_predicate="rotten_flesh_drop",
                                 searched_volume="击杀点周围 4 格", wake_on="cooldown", retry_after_s=60)
            card_hit("C-969", "确认猎僵尸的腐肉入包")


def _shield_pulse(ex, target):
    """§4.5 定向举盾入口。实际转向、格挡和 stop_on 时序待实测。"""
    return ex.use_item("shield", target={"entity_id": target["id"]}, source="off-hand",
                       ms=1100, stop_on=("hurt", "death"))


def _check_shield_stance(state, status, origin):
    if reason := gate_reason(state, status):
        raise Replan(reason)
    x, y, z = _position(status["pos"])
    ox, oy, oz = _position(origin["pos"])
    if y < oy:
        raise Replan("举盾后跌落到低于开战站位的位置，撤离重规划")
    if math.hypot(x - ox, z - oz) > _SHIELD_KNOCKBACK_LIMIT:
        raise Replan(f"举盾后水平击退超过 {_SHIELD_KNOCKBACK_LIMIT:g} 格，撤离重规划")


def _lower_shield(ex, state, *, suppress_error):
    try:
        if suppress_error and state.st.get("alive") is False:
            return
        if ex.posture(shield=False).get("blocking") is not False:
            raise Replan("收盾后未确认 blocking=false")
    except (ApiError, Replan):
        if not suppress_error:
            raise
    finally:
        state.invalidate_inventory()
        stop_activity(ex, state, items=("shield",))


@register
class DeflectSkeletonArrow(Skill):
    name = "deflect_skeleton_arrow"
    description = "用副手盾牌格挡骷髅弹射物"
    goal = "adv:deflect_arrow"
    verified = "live"

    @classmethod
    def blocked(cls, state):
        if DEFLECT in (getattr(state, "completed_advancements", None) or ()):
            card_hit("C-895", "挡箭进度已完成，禁止再次派发格挡")
            return "已完成 deflect_arrow，无需再格挡骷髅箭"
        status = state.snapshot()
        if reason := gate_reason(state, status) or blocked_loadout(state, shield_plan(state)):
            return reason
        nearest = status.get("nearest_hostile")
        if isinstance(nearest, dict) and bare(nearest.get("name")) in SKELETONS:
            distance = nearest.get("dist")
            if type(distance) in (int, float) and 0 <= distance <= _DEFLECT_HINT_RADIUS:
                return ""
        try:
            origin = _position(status.get("pos"))
        except Replan:
            origin = None
        if origin is not None and any(
            _shield_source(row) and math.dist(origin, row["pos"]) <= _DEFLECT_HINT_RADIUS
            for scan in state.recent_entity_observations(after=-math.inf)
            for row in scan.rows
        ):
            return ""
        card_hit("C-895", "24 格内无骷髅观测，禁止派发格挡")
        return "附近未观察到骷髅，暂不触发格挡"

    @classmethod
    def material_plan(cls, args: dict, state) -> MaterialPlan:
        return shield_plan(state).materials

    def run(self, ex, state):
        if bare(DEFLECT) in completed(ex):
            return
        _fresh_inventory(ex, state)
        plan = shield_plan(state)
        if reason := blocked_loadout(state, plan):
            raise Replan(reason)
        def choose():
            return select_encounter(ex, state, _shield_source, description="有掩体退路的骷髅或沙漠骷髅",
                                    missing="safe_skeleton_arrow_lane", max_distance=12, aimed=True,
                                    night_source=True, allow_solo_hunt=bool(state.count("shield")) and
                                    night_hunt_opener(state, state.snapshot(), "skeleton"))

        scene = choose()
        attempted = False
        successful = False
        try:
            yield from prepare_loadout(ex, state, plan)
            yield from equip_item(ex, state, "shield", slot="off-hand")
            scene = prepared_scene(ex, state, scene, choose, aimed=True)
            shield_origin = scene.origin
            epoch = ex._preempt_epoch

            def check_preempted():
                if ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent":
                    raise Replan("举盾被安全层抢占（interrupted_by=stop）")

            check_preempted()
            try:
                for _ in range(3):
                    attempted = True
                    target_id = scene.target["id"]
                    if scene.night_opener:
                        card_hit("C-1234", "首镐后对已核验的近场落单骷髅先举盾取挡箭分")
                    try:
                        receipt = _shield_pulse(ex, scene.target)
                    except (ApiError, Replan) as exc:
                        # §4: stop_on=hurt can return an error instead of a partial result.
                        code, extra = failure(exc)
                        if code != "interrupted" or extra.get("cause") != "hurt":
                            raise
                        receipt = None
                        yield rec("use_item", item="shield", target=target_id, error_code=code, error=extra)
                    else:
                        yield rec("use_item", receipt, item="shield", target=target_id)
                    check_preempted()
                    if receipt is not None and receipt.get("interrupted_by") == "stop":
                        raise Replan("举盾被 /stop 主动停止（interrupted_by=stop）")
                    after_pulse = check_after_action(ex, state, scene, stay=False, allow_minor_hurt=True)
                    _check_shield_stance(state, after_pulse, shield_origin)
                    if receipt is None:
                        card_hit("C-152", "举盾受击中断无部分回执，复核站位后继续确认格挡进度")
                    _fresh_inventory(ex, state)
                    confirmed = bare(DEFLECT) in completed(ex)
                    check_preempted()
                    yield rec("combat_progress", {DEFLECT: confirmed})
                    if confirmed:
                        successful = True
                        break
                    check_preempted()
                    # A push may finish while the advancement read or the yield is in flight.
                    after_pulse = check_after_action(ex, state, scene, stay=False, allow_minor_hurt=True)
                    _check_shield_stance(state, after_pulse, shield_origin)
                    moved = _cell(after_pulse["pos"]) != _cell(scene.origin["pos"])
                    hurt = after_pulse["health"] < scene.origin["health"]
                    # Refresh the original target, flank and retreat from the new stance;
                    # the displacement budget stays tied to the first pulse.
                    scene = refresh_encounter(ex, state, replace(scene, origin=after_pulse), aimed=True)
                    _check_shield_stance(state, state.snapshot(), shield_origin)
                    if state.count("shield") == 0:
                        raise Replan("本次举盾后盾牌已不可用")
                    check_preempted()
                    if moved:
                        card_hit("C-152", "跨格击退仍在原位 2.5 格内，重新确认脚下、侧敌和退路")
                    if moved or hurt:
                        card_hit("C-621", "举盾后复核落脚、侧敌和退路，放行跨格位移或轻伤")
            finally:
                if attempted:
                    _lower_shield(ex, state, suppress_error=not successful)
            if not successful:
                raise Replan("举盾等待达到 3 次上限，未确认弹射物格挡进度")
        except (ApiError, Replan) as exc:
            yield from interrupted(ex, state, scene, exc)
            raise


def _backstop_candidates(ex, state):
    observed = scan_blocks(ex, state, _BACKSTOPS, radius=14, limit=6)
    return tuple((x + 0.5, y + 0.5, z + 0.5) for x, y, z in
                 (block["pos"] for block in observed["blocks"]))


_DAY_SHOT_TARGETS = frozenset(("cow", "sheep", "pig", "chicken", "spider"))


def _day_shot_candidate(entity):
    if entity is None:
        return False
    name = bare(entity.get("name"))
    category = "other" if name == "spider" else "animal"
    health = entity.get("health")
    return (
        name in _DAY_SHOT_TARGETS and entity.get("type") == category
        and (health is None or (type(health) in (int, float) and health > 0))
    )


def _arrow_hit_encounter(ex, state, hostile_target):
    from .combat_scene import _no_entity, _observe

    origin, entities = _observe(ex, state)
    if bare(origin["dimension"]) == "overworld" and origin.get("is_day") is True and len(entities) < 40:
        scene, _ = find_encounter(
            ex, state, origin, entities, _day_shot_candidate, min_distance=4, max_distance=14, aimed=True,
            allow_open_field_mobs=_DAY_SHOT_TARGETS, target_isolation_radius=6,
        )
        if scene is not None:
            return scene
    scene, _ = find_encounter(ex, state, origin, entities, hostile_target, max_distance=14, aimed=True)
    if scene is not None:
        return scene
    # shoot_arrow requires player_hurt_entity; a backstop cannot earn this advancement.
    raise _no_entity("有安全射界和退路的实体目标", "safe_combat_shot")


def _shot_encounter(ex, state, *, crossbow_only, rockets):
    if not rockets and not (crossbow_only and overworld_day(state.snapshot())):
        allowed = _allowed_vanilla_hostiles()

        def hostile_target(entity):
            return _hostile(entity) and bare(entity["name"]) in allowed

        if not crossbow_only:
            return _arrow_hit_encounter(ex, state, hostile_target)
        try:
            return select_encounter(ex, state, hostile_target, description="有安全射界和掩体退路的目标",
                                    missing="safe_combat_shot", max_distance=14, aimed=True)
        except EnvBlocked:
            pass
    return select_encounter(
        ex, state, lambda entity: False, description="可安全承接弩弹的实心挡墙",
        missing="safe_crossbow_backstop", max_distance=14, aimed=True, backstops=_backstop_candidates(ex, state),
        min_distance=8 if rockets else 2, splash_radius=5 if rockets else 0,
    )


def _fire(ex, state, *, crossbow_only):
    from .combat_materials import bow_prep_plan
    from .combat_scene import _safe_status

    primary = OL_BETSY if crossbow_only else SHOOT_ARROW
    initial = completed(ex)
    if bare(primary) in initial:
        return
    _fresh_inventory(ex, state)
    plan = ranged_plan(state, crossbow_only=crossbow_only, allow_bow_prep=True)
    if reason := blocked_loadout(state, plan):
        raise Replan(reason)

    def choose():
        return _shot_encounter(ex, state, crossbow_only=crossbow_only, rockets=plan.ammo == ROCKET)

    scene = None
    if plan.ammo is not None:
        try:
            scene = choose()
        except EnvBlocked:
            if plan.weapon != "bow" or (prep := bow_prep_plan(state)) is None:
                raise
            plan = prep
    if scene is None:
        _safe_status(ex, state)
        yield from prepare_loadout(ex, state, plan)
        return

    try:
        yield from prepare_loadout(ex, state, plan)
        if _day_shot_candidate(scene.target):
            check_after_action(ex, state, scene, stay=False)
            scene = choose()  # Recheck daylight, neutrality and the open escape route after crafting.
        else:
            scene = prepared_scene(ex, state, scene, choose, aimed=True)
        _fresh_inventory(ex, state)
        current_plan = ranged_plan(state, crossbow_only=crossbow_only)
        if (current_plan is None or current_plan.crafts or current_plan.weapon != plan.weapon
                or current_plan.ammo != plan.ammo):
            raise Replan("射击前兼容弹药或武器与已声明物资不一致")
        try:
            target = {"entity": scene.target} if scene.target is not None else {"pos": scene.aim}
            if crossbow_only and plan.ammo != ROCKET and scene.target is None and overworld_day(state.snapshot()):
                card_hit("C-1390", "白天对已核验的挡板发射弩箭，不主动交战")
            evidence = yield from shoot_projectile(ex, state, **target, weapon=plan.weapon,
                                                   retreat_pos=scene.retreat, max_distance=scene.max_distance)
        finally:
            stop_activity(ex, state, items=("bow", "crossbow"))
        check_after_action(ex, state, scene)
        yield rec("combat_shot", evidence["receipt"], ammo_spent=evidence["ammo_spent"], weapon=plan.weapon)
        spent = {item: count for item, count in evidence["ammo_spent"].items() if count > 0}
        if spent != {plan.ammo: 1}:
            raise Replan("射击后的实际弹药扣减与本次预留不一致")
        if _day_shot_candidate(scene.target):
            card_hit('C-791', '拿到线后合弓射箭或合竿钓鱼')
        wanted = (SHOOT_ARROW, OL_BETSY) if plan.weapon == "crossbow" else (SHOOT_ARROW,)
        await_both = len(wanted) == 2 and scene.target is not None and plan.ammo != ROCKET
        yield from confirm_progress(ex, wanted, primary, initial=initial, await_all=await_both,
                                    check=lambda: check_after_action(ex, state, scene))
    except (ApiError, Replan) as exc:
        yield from interrupted(ex, state, scene, exc)
        raise


class _RangedSkill(Skill):
    crossbow_only = False

    @classmethod
    def blocked(cls, state):
        return gate_reason(state, state.snapshot()) or blocked_loadout(
            state, ranged_plan(state, crossbow_only=cls.crossbow_only, allow_bow_prep=True))

    @classmethod
    def material_plan(cls, args: dict, state) -> MaterialPlan:
        plan = ranged_plan(state, crossbow_only=cls.crossbow_only, allow_bow_prep=True)
        return plan.materials if plan is not None else ()

    def run(self, ex, state):
        yield from _fire(ex, state, crossbow_only=self.crossbow_only)


@register
class ShootMob(_RangedSkill):
    name = "shoot_mob"
    description = "用弓或弩发射真箭并验证对实体造成伤害"
    goal = "adv:shoot_arrow"
    verified = "live"


@register
class FireCrossbow(_RangedSkill):
    name = "fire_crossbow"
    description = "用弩发射箭或烟花并核对服务器进度"
    goal = "adv:ol_betsy"
    verified = "live"
    crossbow_only = True
