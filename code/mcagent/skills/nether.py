"""T1 obsidian acquisition and Nether portal entry."""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .gravel import craft_igniter, has_ignition_material
from .interaction import use_item_on
from .items import NAV_FAIL_CODES
from .iron_lava import stationary_lava_footing
from .mining_terrain import mining_name
from .nether_cast import cast_supplied
from .nether_core import ensure_gold_armor
from .nether_landing_scout import ensure_piglin_gold_armor, record_nether_landing
from .nether_mining import (
    _durable_pick, _gather_flint, _harvest_obsidian, _harvest_ruined_portal, _obsidian_underground,
    _recover_work_standing, _require_cast_water, _take_available, _work_standing,
    mine_local_dry_obsidian, mine_pool_portal_stock,
)
from .nether_portal import (
    Entry, _choose_build_plan, _find_activated_portal, _material_scaffold,
    build_pattern, build_shaped_portal, cast_scaffold,
    nether_blast_block_shortfall, nether_preflight_missing, nether_preflight_ready,
    nether_preflight_reasons,
    read_first_touch_landing, return_from_first_touch, traverse_portal, verify_portal_landing,
)
from .nether_portal_gallery import build_gallery_portal, gallery_exhausted
from .nether_portal_recovery import cast_portal, prepare_portal_buckets, recover_partial_portal
from .nether_portal_site import record_site_failure
from .nether_site import (
    FLUID, OBSIDIAN, PORTAL, _cell, _center, _dimension, _ground, _hazard, _name, _near, _pos, _standing, _walk,
    portal_igniter,
)
from .night_shelter import safe_for_night_work
from .observations import completed_advancements
from .observations import refresh_inventory as _inventory
from .reach import settle_dry_landing
from .registry import register
from .ruined_portal import ruined_portal_site
from .spawn_shelter import _blast_block_count, build_nether_bunker_flow
from .surface_return import is_underground
from .world_memo import memo_for


def _ignite_with_lava(ex, state, pos):
    """Reserved for P8 coverage of ignition by lava."""
    raise Replan("岩浆引燃门框等待靶场验证")


def _recover_portal_start(ex, state, status):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    health, hurt_at = status.get("health", 20), state.last_hurt_at

    def safe(st, *, shallow=False):
        if st is None or st.get("on_lava"):
            return False
        if shallow and not (st.get("on_ground") is True and st.get("in_water")):
            return False
        hazard = _hazard({**st, "in_water": False}) if shallow else _hazard(st)
        return (st.get("ready") is True and _dimension(st) == "overworld" and not hazard
                and state.world_scope() == scope and ex._preempt_epoch == epoch
                and not state.safety_intent and not state.get_active_escape()
                and st.get("health", 20) >= health and state.last_hurt_at <= hurt_at
                and not state.get_recent_hurt())

    if safe(status, shallow=True):
        from .camp_plan import is_protected_cell
        from .items import AIR, PASSABLE_COVER, bare, best_pickaxe, pick_placeable
        from .nav import PLACE_REACH, overlaps_player_aabb
        from .nether_portal_site import _can_cut, _dig_neighbors
        from .nether_site import _above, _flag, _neighbors, _stable_block, _standable, _stance_clear
        from .observations import observe_block
        from .sightline import can_reach_block

        start = _cell(_pos(status))
        neighbors = _neighbors(start)
        stop = ("hurt", "death")

        def read(pos):
            return observe_block(ex, pos, force=True)

        def still_here(st):
            return safe(st, shallow=True) and _cell(_pos(st)) == start

        def landed(st):
            return safe(st) and _standing(ex, st, through_portal=True)

        def attempt(action, target, call, misses):
            try:
                receipt = call()
            except Replan as exc:
                code, detail = failure(exc)
                if code not in (*misses, "interrupted", "dimension_changed") or "抢占" in str(exc):
                    raise
                step = rec(action, pos=list(target), error_code=code, error=detail)
                interrupted = (code in ("interrupted", "dimension_changed") or detail.get("interrupted_by")
                               or detail.get("dimension_changed"))
            else:
                step = rec(action, receipt, pos=list(target))
                interrupted = receipt.get("interrupted_by") or receipt.get("dimension_changed")
            yield step
            after = state.refresh_status(ex.client, max_age_s=0)
            return None if interrupted else after

        fluids = FLUID | {"flowing_water", "flowing_lava"}

        def dry_block(block):
            name = bare(block.get("name"))
            return bool(name) and name not in fluids and not _flag(block, "waterlogged")

        if dry_block(read(_ground(start))):
            for target in (*neighbors, start):
                if (overlaps_player_aabb(_pos(status), target) or is_protected_cell(target)
                        or bare(read(target).get("name")) != "water"
                        or not can_reach_block(ex, status, target, reach=PLACE_REACH, passable=AIR | {"water"})):
                    continue
                state.refresh_inventory(ex.client)
                try:
                    item = pick_placeable(state)
                except Replan:
                    break
                # field.place_block only accepts dry placement space; use Executor for fluid replacement.
                status = yield from attempt(
                    "place", target, lambda: ex.place(item, pos=list(target), stop_on=stop, retries=0),
                    ("place_failed", "occupied", "no_support", "blocked_by_self", "out_of_reach", "missing_item"),
                )
                if landed(status):
                    card_hit("C-1629", "浅水建门放方块排水后恢复干地站位")
                    return status
                if not still_here(status):
                    return None

        # Prefer a confirmed open bank to cutting any blocks.
        dest = next((pos for pos in neighbors if _standable(ex, pos, fresh=True)), None)
        if dest is None:
            pick = best_pickaxe(state)

            def cuttable(pos, block):
                name = bare(block.get("name"))
                soft = name in PASSABLE_COVER or name in {
                    "dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "moss_block", "mud", "clay",
                }
                return (_can_cut(block) and (soft or pick) and not is_protected_cell(pos)
                        and all(dry_block(read(adj)) for adj in _dig_neighbors(pos)))

            for pos in neighbors:
                if not _stable_block(read(_ground(pos)), stance=True):
                    continue
                cuts = [(at, block) for at in (_above(pos), pos)
                        if not _stance_clear(block := read(at))]
                if not cuts or not all(cuttable(at, block) for at, block in cuts):
                    continue
                for at, _ in cuts:
                    if (not cuttable(at, read(at)) or not can_reach_block(
                            ex, status, at, passable=AIR | PASSABLE_COVER | {"water"}, reject_waterlogged=True)):
                        break
                    card_hit("C-1629", "浅水建门轻清干燥邻格")
                    status = yield from attempt(
                        "dig", at, lambda: ex.dig(list(at), collect=False, stop_on=stop, retries=0),
                        ("dig_unconfirmed", "nothing_to_dig", "undiggable", "out_of_reach", "protected_region"),
                    )
                    if not still_here(status):
                        return None
                    if not _stance_clear(read(at)):
                        break
                if _standable(ex, pos, fresh=True):
                    dest = pos
                    break

        if dest is not None:
            after = yield from attempt(
                "move_to", dest, lambda: ex.move_to(pos=_center(dest), rng=0, retries=0, stop_on=stop),
                (*NAV_FAIL_CODES, "timeout"),
            )
            if landed(after) and _cell(_pos(after)) == dest:
                card_hit("C-1629", "浅水建门横移至干燥同层邻格")
                return after
        return None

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
        "mine_first": Param(bool, "备水前先查近场安全黑曜石，实收后不再取水", default=False, internal=True),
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
        if state.count(OBSIDIAN) < self.args["count"] and not _durable_pick(state):
            # C-1561: a ruined-portal chest does not justify a long trip that still cannot mine obsidian.
            card_hit("C-1561", "缺钻石/下界合金镐，mine_obsidian 不进候选")
            return False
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
                before = state.count(OBSIDIAN)
                if self.args["mine_first"] and before < self.args["count"] and _durable_pick(state):
                    status = state.refresh_status(ex.client, max_age_s=0)
                    if (_dimension(status) == "overworld" and _work_standing(ex, status)
                            and safe_for_night_work(state, status, clear_dist=8.0, min_hp=8.0)):
                        yield from mine_local_dry_obsidian(ex, state, self.args["count"],
                                                           underground=_obsidian_underground(ex, state))
                        if state.count(OBSIDIAN) > before:
                            return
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
        "first_touch": Param(bool, "首次摸门：进门拿成就后立刻原路回主世界，不建掩体", default=False,
                             internal=True),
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
        memo = memo_for(state)
        need = memo.portal_obsidian_target()
        if (state.count(OBSIDIAN) >= need or memo.has_active_portal(dimension="overworld")
                or cast_supplied(state) or (need < 10 and _durable_pick(state))):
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
        need = memo_for(state).portal_obsidian_target()
        igniter = portal_igniter(state)
        if state.count(OBSIDIAN) < need and cast_supplied(state):
            materials = [(item, 1, "borrow") for item in ("water_bucket", "bucket")
                         if state.count(item)]
            if lava := min(need - state.count(OBSIDIAN), state.count("lava_bucket")):
                materials.append(("lava_bucket", lava, "consume"))
            if scaffold := cast_scaffold(state):
                materials.append((scaffold, 24, "borrow"))
            if igniter is None:
                materials.extend((item, 1, "consume") for item in ("iron_ingot", "flint"))
            else:
                materials.append((igniter, 1, "consume" if igniter == "fire_charge" else "borrow"))
            return tuple(materials)
        count = min(need, state.count(OBSIDIAN))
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
        first_touch = self.args["first_touch"]
        if _dimension(status) == "nether" and not build_only:
            landing = (read_first_touch_landing(ex, state) if first_touch
                       else verify_portal_landing(ex, state))
            if isinstance(landing, dict) and landing.get("pos"):
                memo_for(state).record_active_portal(landing["pos"], dimension="the_nether")
            record_nether_landing(ex, state, return_portal=landing.get("return_portal"))
            if first_touch:
                yield from return_from_first_touch(ex, state, landing, before_hp=status.get("health"))
            return
        if _dimension(status) != "overworld":
            raise Replan("未确认主世界的安全站位，请先离开流体或危险边缘")
        unstable_start = not _standing(ex, status, through_portal=True)
        if unstable_start:
            status = yield from _recover_portal_start(ex, state, status)
            if status is None:
                card_hit("C-1324", "恢复后仍无安全建门站位，挂起至离开当前区域")
                raise EnvBlocked("站位不稳：未确认主世界的安全站位，请先离开流体或危险边缘",
                                 missing_predicate="safe_portal_start",
                                 searched_volume="当前站位及适用时的同层四向邻格",
                                 wake_on="chunk_moved")
        if not build_only and not first_touch and self.args["strict_preflight"]:
            missing = nether_preflight_missing(state)
            if missing:
                reasons = nether_preflight_reasons(state)
                detail = "；".join(f"{code}（{reasons.get(code, '')}）" for code in missing)
                raise Replan(f"下界远征行前检查未通过，缺少：{detail}")
        start = _cell(_pos(status))
        entry = _find_activated_portal(ex, state, start)
        memo = memo_for(state)
        if entry is None and memo.has_active_portal(dimension="overworld"):
            anchors = memo.active_portals(dimension="overworld")
            if anchors:
                anchor = min(anchors, key=lambda p: sum((a - b) ** 2 for a, b in zip(p, start)))
                card_hit("C-1636", "先接近最近的已知主世界活动门，再复扫入口")
                try:
                    receipt = ex.move_to(pos=_center(anchor), rng=3, retries=0, stop_on=("hurt", "death"))
                except Replan as exc:
                    code, detail = failure(exc)
                    if code not in NAV_FAIL_CODES and code != "timeout":
                        raise
                    yield rec("move_to", pos=list(anchor), error_code=code, error=detail)
                else:
                    yield rec("move_to", receipt, pos=list(anchor), purpose="reuse_active_portal")
                status = state.refresh_status(ex.client, max_age_s=0)
                if (_dimension(status) != "overworld" or not _standing(ex, status, through_portal=True)
                        or state.get_recent_hurt()):
                    raise Replan("接近已知活动门后站位、维度或敌情已变化")
                entry = _find_activated_portal(ex, state, _cell(_pos(status)))
            if entry is None:
                card_hit("C-1636", "已知活动门不可达，挂起而不重找燧石")
                raise EnvBlocked("主世界已有活动下界门，当前站位暂无法触达该门位",
                                 missing_predicate="reachable_active_portal",
                                 searched_volume="已知主世界活动门与相邻干地落脚点", wake_on="chunk_moved")
        constructed = entry is None
        if constructed:
            entry = yield from self._prepare_portal(ex, state, start, unstable_start=unstable_start)
        if not constructed:
            memo.record_active_portal(entry.foot, dimension="overworld")
        if build_only:
            card_hit("C-1117", "主世界活动门已确认并登记，不穿门")
            return
        if constructed and not first_touch and self.args["strict_preflight"] and nether_blast_block_shortfall(state):
            raise Replan("主世界活动门已登记；施工后请先补齐下界远征防爆建材，再穿门")
        if not first_touch:
            yield from ensure_gold_armor(ex, state, optional=True)
            yield from ensure_piglin_gold_armor(ex, state)
        before_hp = state.st.get("health")
        landing = yield from traverse_portal(ex, state, entry, first_touch=first_touch)
        if isinstance(landing, dict) and landing.get("pos"):
            memo.record_active_portal(landing["pos"], dimension="the_nether")
        yield rec("portal_landing", landing, source_dimension="overworld", source_portal=list(entry.foot),
                  advancement_confirmed="story/enter_the_nether" in completed_advancements(ex, require_ready=False))
        record_nether_landing(ex, state, source_portal=entry.foot, return_portal=landing.get("return_portal"))
        if first_touch:
            yield from return_from_first_touch(ex, state, landing, before_hp=before_hp)
            return
        if self.args.get("auto_bunker") and _blast_block_count(state) >= 20:
            yield from build_nether_bunker_flow(ex, state, memo, skill_name=self.name)

    def _prepare_portal(self, ex, state, start, *, unstable_start):
        memo = memo_for(state)
        cast = state.count(OBSIDIAN) < memo.portal_obsidian_target() and cast_supplied(state)
        igniter = portal_igniter(state)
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
        had_partial = bool(memo.partial_portals(dimension="overworld"))
        prepared = (yield from recover_partial_portal(ex, state)) if had_partial else None
        if prepared is None and had_partial:
            start = _cell(_pos(state.st))
            if memo.has_active_portal(dimension="overworld"):
                if (entry := _find_activated_portal(ex, state, start)) is not None:
                    return entry
        plan = _choose_build_plan(ex, state, start, ruins_only=True) if prepared is None else None
        if prepared is not None:
            cast = False
        elif plan is not None:
            snap = state.world_scope(), ex._preempt_epoch, state.last_hurt_at, state.hp
            try:
                prepared = yield from self._place_portal_plan(ex, state, start, plan)
            except Replan as err:
                record_site_failure(ex, state, snap, "ruin", plan.frame, err)
                raise
            card_hit("C-1249", "用库存优先补齐已有残框")
            cast = False
        elif state.count(OBSIDIAN) < 10:
            yield from mine_pool_portal_stock(ex, state, 10, reserve_lava_for_frame=cast_supplied(state))
            start = _cell(_pos(state.st))
            if state.count(OBSIDIAN) >= 10:
                cast = False
                card_hit("C-1616", "池边已实收十块门框材料，直接在当前地点建门")
            elif cast_supplied(state):
                cast = True
                yield from prepare_portal_buckets(ex, state)
                if not state.count("water_bucket"):
                    yield from _require_cast_water(ex, state)
                    card_hit("C-908", "前往岩浆池之前装好铸门水桶")
                start = _cell(_pos(state.st))
                prepared = yield from cast_portal(ex, state, start, recover_standing=_recover_portal_start,
                                                  unstable_start=unstable_start)
                start = _cell(_pos(state.st))
                cast = state.count(OBSIDIAN) < 10
        build_from_stock = prepared is None and state.count(OBSIDIAN) >= 10 and igniter == "flint_and_steel"
        if prepared is None and state.count(OBSIDIAN) >= 10:
            if is_underground(state):
                # C-1527: a full stack is usually earned inside a mine shaft; cut the
                # backed 4x5 face and its work room before falling back to the surface.
                prepared = yield from build_gallery_portal(ex, state, start)
                if prepared is None and gallery_exhausted(state):
                    card_hit("C-1527", "地下门厅四向邻墙均不合格，转返地表建门")
                    raise EnvBlocked(
                        "地下门厅四向邻墙均不合格：按返表流程回地面，在地表 32 格内找平地或用圆石垫 4×1 地基建门",
                        missing_predicate="safe_portal_site",
                        searched_volume="地下当前矿道四向邻墙的 4x5x2 门厅及外圈",
                        wake_on="cooldown", retry_after_s=5.0)
            if prepared is None:
                prepared = yield from build_shaped_portal(ex, state, start, cast=False)
        if prepared is not None:
            foot, stand = prepared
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
        activated = False
        scope = state.world_scope()

        def confirm_ignition(receipt):
            nonlocal activated
            if (not receipt.get("dimension_changed") and state.world_scope() == scope
                    and mining_name(ex, foot, force=True) == PORTAL):
                memo.record_active_portal(foot, dimension="overworld")
                activated = True

        evidence = yield from use_item_on(ex, state, list(sill), igniter, on_receipt=confirm_ignition)
        if not activated:
            confirm_ignition(evidence["receipt"])
            if not activated:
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
