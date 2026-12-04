"""T1 obsidian acquisition and Nether portal entry."""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, rec
from .gravel import craft_igniter, has_ignition_material
from .interaction import use_item_on
from .iron_lava import stationary_lava_footing
from .landmark_nav import LandmarkRouteBlocked
from .mine_return import ensure_crafting_table_ready
from .nether_cast import cast_supplied
from .nether_cast_access import approach_lava_pool
from .nether_core import ensure_gold_armor
from .nether_mining import (
    _durable_pick, _gather_flint, _harvest_obsidian, _harvest_ruined_portal, _recover_work_standing,
    _require_cast_water, _take_available, _work_standing,
)
from .nether_portal import (
    Entry, _cast_portal_frame_from_lava, _choose_build_plan, _find_activated_portal, _material_scaffold,
    build_pattern, build_shaped_portal, cast_scaffold,
    nether_blast_block_shortfall, nether_preflight_missing, nether_preflight_ready, traverse_portal, verify_portal_landing,
)
from .nether_portal_site import record_site_failure
from .nether_site import (
    FLUID, OBSIDIAN, PORTAL, _cell, _dimension, _ground, _hazard, _name, _near, _pos, _standing, _walk,
    portal_igniter,
)
from .observations import completed_advancements
from .observations import refresh_inventory as _inventory
from .reach import settle_dry_landing
from .recipes import craft_recipe
from .registry import register
from .ruined_portal import ruined_portal_site
from .spawn_shelter import _blast_block_count, build_nether_bunker_flow
from .world_memo import memo_for


def _ignite_with_lava(ex, state, pos):
    """Reserved for P8 coverage of ignition by lava."""
    raise Replan("岩浆引燃门框等待靶场验证")


def _recover_portal_start(ex, state, status):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    health, hurt_at = status.get("health", 20), state.last_hurt_at

    def safe(st):
        return (st.get("ready") is True and _dimension(st) == "overworld" and not _hazard(st)
                and state.world_scope() == scope and ex._preempt_epoch == epoch
                and not state.safety_intent and not state.get_active_escape()
                and st.get("health", 20) >= health and state.last_hurt_at <= hurt_at
                and not state.get_recent_hurt())

    if not safe(status):
        return None
    if status.get("on_ground") is False:
        card_hit("C-1173", "主世界建门前短等干地落脚")
        status = settle_dry_landing(ex, state)
        if not safe(status):
            return None
        if _standing(ex, status, through_portal=True):
            return status
    if status.get("on_ground") is not True or _name(ex, _ground(_cell(_pos(status)))) in FLUID:
        return None
    if (yield from _recover_work_standing(ex, state, status, "overworld")):
        landed = state.st
        if safe(landed) and _standing(ex, landed, through_portal=True):
            card_hit("C-1173", "主世界建门前横移一格并确认安全站位")
            return landed
    return None


@register
class MineObsidian(Skill):
    name = "mine_obsidian"
    description = "优先采收现成黑曜石，主世界不足时可从静止岩浆源浇铸"
    params = {
        "count": Param(int, "本轮目标持有的普通黑曜石数量", default=1, min=1, max=16),
        "fill_bucket": Param(bool, "只从近场、台账或露面水源装水，不追踪岩浆", default=False, internal=True),
    }
    goal = "acq:obsidian"
    verified = "live"

    def __init__(self, **args):
        super().__init__(**args)
        if self.args["fill_bucket"]:
            self.goal = "acq:obsidian_water"

    def can_start(self, state):
        if self.args["fill_bucket"]:
            return state.ready and _dimension(state.st) == "overworld" and bool(state.count("bucket"))
        return super().can_start(state)

    @classmethod
    def blocked(cls, state):
        if state.count(OBSIDIAN):
            return ""
        dimension = _dimension(state.st)
        if not state.ready or dimension not in {"overworld", "nether"}:
            return "需先确认当前维度和状态，才能找可及容器或安全矿面"
        pick = _durable_pick(state)
        if dimension == "overworld" and ruined_portal_site(state, need_frame=bool(pick)) is not None:
            return ""
        if not pick:
            return "采黑曜石需要有耐久的钻石镐或下界合金镐"
        # A water bucket is only required for casting, not looting or mining existing obsidian.
        return ""

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        if args.get("fill_bucket"):
            return (("bucket", 1, "borrow"),)
        if state.count(OBSIDIAN) >= args.get("count", 1) or not (pick := _durable_pick(state)):
            return ()
        materials = [(pick, 1, "borrow")]
        if _dimension(state.st) == "overworld":
            water = min(2, state.count("water_bucket"))
            empty = min(2 - water, state.count("bucket"))
            if water:
                materials.append(("water_bucket", water, "borrow"))
            if empty:
                materials.append(("bucket", empty, "borrow"))
        return tuple(materials)

    def run(self, ex, state):
        _inventory(ex, state)
        if self.args["fill_bucket"]:
            if not state.count("water_bucket"):
                card_hit("C-1068", "黑曜石目标先补水，不追岩浆")
                yield from _require_cast_water(ex, state)
            return
        count = self.args["count"]
        if state.count(OBSIDIAN) >= count:
            return
        status = state.refresh_status(ex.client, max_age_s=0)
        dimension = _dimension(status)
        swept_portal = False
        while dimension == "overworld" and ruined_portal_site(
            state, status, need_frame=bool(_durable_pick(state)),
        ) is not None:
            if not (yield from _harvest_ruined_portal(ex, state, count)):
                break
            swept_portal = True
            if state.count(OBSIDIAN) >= count:
                return
            status = state.refresh_status(ex.client, max_age_s=0)
            dimension = _dimension(status)
            if _durable_pick(state):
                break
        if swept_portal and not _durable_pick(state):
            card_hit("C-1104", "已查废弃门且缺钻石级镐，跳过普通黑曜石扫描")
            raise EnvBlocked("废弃门未补足黑曜石，剩余采掘需有耐久的钻石镐或下界合金镐",
                             missing_predicate="durable_obsidian_pick",
                             searched_volume="附近可访问的已知废弃门箱",
                             wake_on="inventory_changed")
        if dimension not in {"overworld", "nether"} or (
            not _work_standing(ex, status)
            and not (dimension == "overworld" and stationary_lava_footing(ex, status))
            and not (yield from _recover_work_standing(ex, state, status, dimension))
        ):
            card_hit("C-857", "未确认黑曜石开工站位，挂起至区块变化")
            raise EnvBlocked("未确认安全的黑曜石作业站位",
                             missing_predicate="safe_obsidian_stance",
                             searched_volume="当前站位及适用时的同层四向邻格",
                             wake_on="chunk_moved")
        if not swept_portal:
            yield from _take_available(ex, state, OBSIDIAN, count, dimension)
        # Both form_obsidian (1) and the portal stock fallback (10) pass a held-total goal.
        if state.count(OBSIDIAN) < count:
            yield from _harvest_obsidian(ex, state, count, dimension)


@register
class GatherFlint(Skill):
    name = "gather_flint"
    description = "从已知废弃门取点火物，或采燧石并在铁锭齐备时合打火石"
    params = {"portal_only": Param(bool, "仅从已知废弃下界门的箱子寻找点火物", default=False)}
    goal = "acq:flint"
    verified = "live"

    @classmethod
    def blocked(cls, state) -> str:
        if not state.ready or _dimension(state.st) != "overworld":
            return "需先确认主世界站位，才能采燧石"
        if has_ignition_material(state) or portal_igniter(state) or state.count("gravel") or state.count("iron_ingot"):
            return ""
        if ruined_portal_site(state) is not None:
            return ""
        return "先备好制作打火石所需的铁锭"

    def can_start(self, state):
        if self.args["portal_only"]:
            return portal_igniter(state) is None and ruined_portal_site(state) is not None
        return super().can_start(state)

    def run(self, ex, state):
        _inventory(ex, state)
        if self.args["portal_only"]:
            yield from _gather_flint(ex, state, "overworld", portal_only=True)
            return
        if portal_igniter(state) is not None:
            return
        if not has_ignition_material(state):
            status = state.refresh_status(ex.client, max_age_s=0)
            if _dimension(status) != "overworld" or not _standing(ex, status, through_portal=True):
                raise Replan("未确认主世界的安全站位，无法采燧石")
            yield from _gather_flint(ex, state, "overworld")
        if portal_igniter(state) is None:
            yield from craft_igniter(ex, state)


@register
class BuildAndEnterPortal(Skill):
    name = "build_and_enter_portal"
    description = "复用活动门或补齐最小门框，进入下界后停步核验"
    params = {
        "allow_lava_ignition": Param(bool, "岩浆引火备选开关，待实测", default=False),
        "strict_preflight": Param(bool, "跨门进下界前是否强制检查护甲、盾牌、点火物、食物和建材", default=False),
        "build_only": Param(bool, "只在主世界准备并记录活动门，不穿门", default=False, internal=True),
        "auto_bunker": Param(bool, "落地后是否立即建 3x3 圆石防恶魂碉堡", default=False),
    }
    goal = "route:nether"
    verified = "live"

    @classmethod
    def blocked(cls, state):
        if not state.ready:
            return "需先等待世界区块和实体就绪（ready=true）"
        dim = _dimension(state.st)
        if dim == "nether":
            return ""
        if dim != "overworld":
            return "需先确认主世界站位，才能查可用下界门"
        if (state.count(OBSIDIAN) >= 10 or memo_for(state).has_active_portal(dimension="overworld")
                or cast_supplied(state)):
            return ""
        return "未发现已点燃的主世界下界门；需 10 块黑曜石或可用的桶、水、岩浆和点火物"

    def can_start(self, state):
        if self.args["build_only"]:
            return _dimension(state.st) == "overworld" and not self.blocked(state)
        return (_dimension(state.st) == "nether" or not self.args["strict_preflight"]
                or nether_preflight_ready(state))

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        if _dimension(state.st) == "nether":
            return ()
        # Reserve a new frame's materials; actual placement is reconciled against the observed site.
        igniter = portal_igniter(state)
        if state.count(OBSIDIAN) < 10 and cast_supplied(state):
            materials = [(item, 1, "borrow") for item in ("water_bucket", "bucket")
                         if state.count(item)]
            if lava := min(10, state.count("lava_bucket")):
                materials.append(("lava_bucket", lava, "consume"))
            if scaffold := cast_scaffold(state):
                materials.append((scaffold, 24, "borrow"))
            if igniter is None:
                materials.extend((item, 1, "consume") for item in ("iron_ingot", "flint"))
            else:
                materials.append((igniter, 1, "consume" if igniter == "fire_charge" else "borrow"))
            return tuple(materials)
        count = min(10, state.count(OBSIDIAN))
        materials = [(OBSIDIAN, count, "consume")] if count else []
        if scaffold := _material_scaffold(state, count):
            materials.append((scaffold, 1, "borrow"))
        if igniter:
            materials.append((igniter, 1, "consume" if igniter == "fire_charge" else "borrow"))
        return tuple(materials)

    def run(self, ex, state):
        _inventory(ex, state)
        status = state.refresh_status(ex.client, max_age_s=0)
        if status.get("ready") is not True:
            raise Replan("世界加载尚未就绪（ready=false），请等新世界区块和实体到齐后再重试")
        build_only = self.args["build_only"]
        if _dimension(status) == "nether" and not build_only:
            landing = verify_portal_landing(ex, state)
            if isinstance(landing, dict) and landing.get("pos"):
                memo_for(state).record_active_portal(landing["pos"], dimension="the_nether")
            return
        if _dimension(status) != "overworld":
            raise Replan("未确认主世界的安全站位，请先离开流体或危险边缘")
        if not _standing(ex, status, through_portal=True):
            status = yield from _recover_portal_start(ex, state, status)
            if status is None:
                card_hit("C-1324", "恢复后仍无安全建门站位，挂起至离开当前区域")
                raise EnvBlocked("未确认主世界的安全站位，请先离开流体或危险边缘",
                                 missing_predicate="safe_portal_start",
                                 searched_volume="当前站位及适用时的同层四向邻格",
                                 wake_on="chunk_moved")
        if not build_only and self.args["strict_preflight"]:
            missing = nether_preflight_missing(state)
            if missing:
                raise Replan(f"下界远征行前检查未通过，缺少：{', '.join(missing)}")
        start = _cell(_pos(status))
        entry = _find_activated_portal(ex, state, start)
        constructed = entry is None
        if constructed:
            entry = yield from self._prepare_portal(ex, state, start)
        memo = memo_for(state)
        memo.record_active_portal(entry.foot, dimension="overworld")
        if build_only:
            card_hit("C-1117", "主世界活动门已确认并登记，不穿门")
            return
        if constructed and self.args["strict_preflight"] and nether_blast_block_shortfall(state):
            raise Replan("主世界活动门已登记；施工后请先补齐下界远征防爆建材，再穿门")
        yield from ensure_gold_armor(ex, state, optional=True)
        landing = yield from traverse_portal(ex, state, entry)
        if isinstance(landing, dict) and landing.get("pos"):
            memo.record_active_portal(landing["pos"], dimension="the_nether")
        yield rec("portal_landing", landing, source_dimension="overworld", source_portal=list(entry.foot),
                  advancement_confirmed="story/enter_the_nether" in completed_advancements(ex, require_ready=False))
        if self.args.get("auto_bunker") and _blast_block_count(state) >= 20:
            yield from build_nether_bunker_flow(ex, state, memo, skill_name=self.name)

    def _prepare_portal(self, ex, state, start):
        cast = state.count(OBSIDIAN) < 10 and cast_supplied(state)
        igniter = portal_igniter(state)
        build_from_stock = state.count(OBSIDIAN) >= 10 and igniter == "flint_and_steel"
        if cast and igniter is None:
            yield rec("craft", ex.craft("flint_and_steel", stop_on=("hurt", "death")), item="flint_and_steel")
            _inventory(ex, state)
            igniter = portal_igniter(state)
            if igniter is None:
                raise Replan("未确认合成的打火石入包")
            card_hit("C-908", "用铁锭和燧石为浇铸门框备好点火")
        elif igniter is None:
            if not has_ignition_material(state):
                yield from _gather_flint(ex, state, "overworld")
            if portal_igniter(state) is None:
                yield from craft_igniter(ex, state)
            igniter = portal_igniter(state)
            if igniter is None:
                if self.args["allow_lava_ignition"]:
                    plan = _choose_build_plan(ex, state, _cell(_pos(state.st)))
                    _ignite_with_lava(ex, state, plan.entry.foot)
                raise Replan("点火需要火焰弹或打火石，打火石配方需 1 铁锭与 1 燧石")
            start = _cell(_pos(state.st))
        plan = _choose_build_plan(ex, state, start, ruins_only=True)
        if plan is not None:
            snap = state.world_scope(), ex._preempt_epoch, state.last_hurt_at, state.hp
            try:
                prepared = yield from self._place_portal_plan(ex, state, start, plan)
            except Replan as err:
                record_site_failure(ex, state, snap, "ruin", plan.frame, err)
                raise
            card_hit("C-1249", "用库存优先补齐已有残框")
            cast = False
        elif cast:
            if not state.count("water_bucket"):
                yield from _require_cast_water(ex, state)
                card_hit("C-908", "前往岩浆池之前装好铸门水桶")
            start = _cell(_pos(state.st))
            try:
                prepared = yield from _cast_portal_frame_from_lava(ex, state, start, ruins_only=True)
            except EnvBlocked as err:
                if err.missing_predicate != "portal_lava_sources":
                    raise
                prepared = None
            if prepared is None:
                start = _cell(_pos(state.st))
                try:
                    prepared = yield from _cast_portal_frame_from_lava(ex, state, start, pool_only=True)
                except EnvBlocked as err:
                    if err.missing_predicate != "portal_lava_sources":
                        raise
                    prepared = None
                start = _cell(_pos(state.st))
        else:
            prepared = None
        if prepared is None and (cast or state.count(OBSIDIAN) >= 10):
            prepared = yield from build_shaped_portal(ex, state, start, cast=cast)
        if prepared is not None:
            foot, stand = prepared
        elif cast:
            if (state.count("iron_ingot") >= 3
                    and sum(state.count(i) for i in ("bucket", "water_bucket", "lava_bucket")) == 1):
                table = yield from ensure_crafting_table_ready(ex, state, local_only=True)
                if table is not None:
                    yield from craft_recipe(ex, state, "bucket", goal_qty=1, table_pos=table, allow_slot_clear=False)
                    card_hit("C-984", "就地合成第二个桶，水与岩浆分桶")
            scope, epoch = state.world_scope(), ex._preempt_epoch
            hurt_at, health = state.last_hurt_at, state.hp
            route_blocked = None
            try:
                start = yield from approach_lava_pool(ex, state, _cell(_pos(state.st)))
            except LandmarkRouteBlocked as err:
                status = state.refresh_status(ex.client, max_age_s=0)
                if (state.world_scope() != scope or ex._preempt_epoch != epoch
                        or state.last_hurt_at > hurt_at or state.hp < health
                        or (state.safety_intent or {}).get("severity") == "urgent"
                        or not _work_standing(ex, status, force=True)):
                    raise Replan("岩浆路线受阻后未确认安全铸门站位，交由避险") from err
                route_blocked = err
                start = _cell(_pos(status))
                card_hit("C-1204", "岩浆池路线受阻，在鲜查干地尝试用携带桶和近场源铸门")
            try:
                foot, stand = yield from _cast_portal_frame_from_lava(ex, state, start)
            except EnvBlocked as err:
                if route_blocked is None or err.missing_predicate != "portal_lava_sources":
                    raise
                card_hit("C-1204", "无可达岩浆池且近场缺岩浆，提示采黑曜石补门框")
                raise EnvBlocked(
                    f"{route_blocked}；近场和随身岩浆不足，可用 mine_obsidian 补齐门框",
                    missing_predicate=err.missing_predicate, searched_volume=err.searched_volume,
                    wake_on="cell_or_inventory_changed",
                ) from err
        else:
            plan = _choose_build_plan(ex, state, start)
            foot, stand = yield from self._place_portal_plan(ex, state, start, plan)
        status = state.refresh_status(ex.client, max_age_s=0)
        sill = _ground(foot)
        if (_dimension(status) != "overworld" or not _standing(ex, status)
                or _cell(_pos(status)) != stand or _name(ex, sill) != OBSIDIAN
                or not _near(_pos(status), sill)):
            raise Replan("点火前未确认可安全触达门内底部黑曜石")
        # §4.4 does not specify which face the backend chooses. Confirm the actual portal block.
        yield from use_item_on(ex, state, list(sill), igniter)
        if _name(ex, foot) != PORTAL:
            raise Replan("点火回执未产生可观察的 nether_portal，停止进门")
        if build_from_stock:
            card_hit("C-1077", "用黑曜石门框库存搭门并成功用打火石点燃")
        if igniter == "fire_charge":
            card_hit("C-989", "火焰弹点燃下界门")
        if cast:
            card_hit("C-984", "铸门后点火确认活动门")
        return Entry(foot, ())

    @staticmethod
    def _place_portal_plan(ex, state, start, plan):
        yield from _walk(ex, state, plan.entry.route, "overworld")
        stand = plan.entry.route[-1] if plan.entry.route else start
        yield from build_pattern(ex, state, plan.frame, stand=stand)
        return plan.entry.foot, stand
