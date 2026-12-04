"""Descend through verified cover without opening the original shelter exit."""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import rec
from .camp_plan import is_protected_cell
from .items import AIR, bare
from .mine_return import is_in_known_mine, record_mine_trail, recorded_mine_waypoints
from .mining import CARDINALS, SOLID_SUPPORT, MineStepUnsafe, dry_footing, mine_step, prepare_mining_pick
from .mining_terrain import mining_blocks, mining_name
from .night_shelter import _is_solid_stable, is_night_shelter_window, safe_for_night_work, shelter_at_stance
from .observations import observe_block
from .shelter_work import (
    _mining_site, _neighbors, _room, require_exit_pick_reserve, require_shelter_worksite,
    shelter_descent_ready, shelter_seals_intact,
)
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .voxel_cache import track_local_mutation

COVERED_MINING_STAIR = "covered_mining_stair"
_AIR = AIR - {"void_air"}
_FOOTING = SOLID_SUPPORT | {"bedrock"}


class CoveredMining:
    """One restricted prospecting run and the return cells it must not cut."""

    def __init__(self, ex, state, *, from_shelter):
        self.ex, self.state = ex, state
        self.scope, self.epoch = state.world_scope(), ex._preempt_epoch
        self.from_shelter = from_shelter
        self.info = None
        self.air, self.reserved = set(), set()
        self.visited = set()
        if from_shelter:
            st, info = require_shelter_worksite(ex, state, excavating=True)
            if not shelter_descent_ready(state, st, info):
                raise Replan("当前封口避难所已不满足下矿条件")
            self._set_shelter(info)
        else:
            st = self.check_stance()
            if not is_in_known_mine(state, st["pos"], require_record=True):
                raise Replan("中低血夜间作业仅限已确认的地下矿道")
            # A later run starting on this stair must still preserve the shelter and its exit reserve.
            info = state.get_sealed_shelter()
            if info and info.get("cap") and info.get("dim") == self.scope[0]:
                here, root = block_cell(st["pos"]), block_cell(info["pos"])
                for trail in recorded_mine_waypoints(state, shelter=True):
                    if block_cell(trail[0]) == root and any(block_cell(pt) == here for pt in trail[1:]):
                        self._set_shelter(info)
                        for pt in trail:
                            x, y, z = block_cell(pt)
                            self.air.update(((x, y, z), (x, y + 1, z)))
                            self.reserved.add((x, y - 1, z))
                            self.visited.add((x, z))
                        self.check_stance()
                        break
        self.origin = block_cell(st["pos"])

    def _set_shelter(self, info):
        self.info = info
        self.site = _mining_site(self.state, info)
        self.air, self.reserved = _room(info)
        x, y, z = block_cell(info["pos"])
        self.reserved.add((x, y - 1, z))

    def check_stance(self):
        st = self.state.refresh_status(self.ex.client, max_age_s=0)
        if (self.ex._preempt_epoch != self.epoch or self.scope != self.state.world_scope()
                or (self.state.safety_intent or {}).get("severity") == "urgent"
                or not st.get("pos") or st.get("on_ground") is not True or not is_night_shelter_window(st)
                or not safe_for_night_work(self.state, st, clear_dist=12.0,
                                           min_hp=14.0 if self.from_shelter else 10.0, client=self.ex.client)):
            raise Replan("夜间覆盖矿道站位不安全，停止作业")
        if not dry_footing(self.ex, block_cell(st["pos"]), _FOOTING):
            raise Replan("夜间覆盖矿道未确认脚下干燥承重与净空")
        if self.info is not None:
            active = self.state.get_sealed_shelter()
            if (not active or not active.get("cap") or active.get("opening")
                    or _mining_site(self.state, active) != self.site
                    or not shelter_seals_intact(self.ex, self.state, self.info)):
                raise Replan("夜间覆盖矿道的原封口已变化，停止作业")
        return st

    def enclosed(self, cuts, origin, *, stair=False):
        """Cuts may join only observed interior air, never an unverified cavity."""
        x, y, z = origin
        if any(c == (x, y - 1, z) or c in self.reserved or is_protected_cell(c) for c in cuts):
            return False
        boundary = {n for c in cuts for n in _neighbors(c)}.difference(cuts)
        blocks = mining_blocks(self.ex, (*cuts, *sorted(boundary)), state=self.state, force=True)
        for cell in boundary:
            block = blocks.get(cell, {})
            if not (_is_solid_stable(block) or (
                (cell in self.air or cell in (origin, (x, y + 1, z))) and bare(block.get("name")) in _AIR
            )):
                return False
        if stair:
            lx, ly, lz = cuts[0]
            if any(bare(blocks[p].get("name")) not in SOLID_SUPPORT for p in ((lx, ly - 1, lz), (lx, ly + 3, lz))):
                return False
        for cell in cuts:
            block = blocks.get(cell, {})
            name = bare(block.get("name"))
            if name not in _AIR and not (name in SOLID_SUPPORT and _is_solid_stable(block)
                                         and block.get("diggable") is not False):
                return False
        return True

    def preserve_pick(self):
        if self.info is not None:
            require_exit_pick_reserve(self.ex, self.state, self.info, needs_pick=True)

    def _step(self, st, *, allowed_picks):
        origin = x, y, z = block_cell(st["pos"])
        self.visited.add((x, z))
        first = self.from_shelter and origin == self.origin

        for dx, dz in CARDINALS:
            landing = lx, ly, lz = x + dx, y - 1, z + dz
            if (lx, lz) in self.visited:
                continue
            cuts = (landing, (lx, ly + 1, lz), (lx, ly + 2, lz))
            if not self.enclosed(cuts, origin, stair=True):
                continue
            committed = False

            def before_action(status, target):
                nonlocal committed
                current = self.check_stance()
                if block_cell(current["pos"]) != origin or block_cell(status["pos"]) != origin:
                    raise Replan("覆盖矿道站位变化，停止下行")
                active = shelter_at_stance(self.state, current) if first else None
                if first and (active is None or not shelter_descent_ready(self.state, current, active)):
                    raise Replan("封口下矿安全状态变化，停止交接")
                if not self.enclosed(cuts, origin, stair=True):
                    raise MineStepUnsafe("cut", "覆盖矿道的围护或支撑已变化")
                if target is not None:
                    if not can_reach_block(self.ex, current, target, reach=DIG_EYE_REACH, reject_waterlogged=True):
                        raise MineStepUnsafe("cut", "当前站位无法触及下阶目标")
                    self.preserve_pick()
                if active is not None and not active.get("departed_for_mine"):
                    self.state.set_sealed_shelter({**active, "departed_for_mine": True})
                committed = True

            try:
                dest, _ = yield from mine_step(self.ex, self.state, landing, allowed_picks=allowed_picks,
                                               known_air=self.air, plug_caves=False, before_action=before_action,
                                               strict=True)
            except MineStepUnsafe as err:
                if committed or err.stage != "cut" or block_cell(self.check_stance()["pos"]) != origin:
                    raise
                continue
            if dest is None or block_cell(self.check_stance()["pos"]) != landing:
                raise Replan("未确认覆盖矿道的落脚点")
            record_mine_trail(self.state, [st["pos"], dest], scope=self.scope, extend=True,
                              shelter=self.info is not None)
            self.air.update(cuts)
            self.air.update((origin, (x, y + 1, z)))
            self.reserved.add((x, y - 1, z))
            if first:
                card_hit("C-285", "保留原封口并确认落脚后交接深层采矿")
                yield rec("shelter_mine_handoff", pos=dest)
            return True
        return False

    def _mine_ore(self, st, cell, *, ores, allowed_picks):
        ex, state = self.ex, self.state
        origin = block_cell(st["pos"])
        if not self.enclosed((cell,), origin) or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
            return
        yield from prepare_mining_pick(ex, state, allowed=allowed_picks)
        st = self.check_stance()
        if (block_cell(st["pos"]) != origin or not self.enclosed((cell,), origin)
                or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH, reject_waterlogged=True)):
            raise Replan("覆盖矿道的矿面或落脚点已变化，停止开采")
        block = observe_block(ex, cell, force=True)
        if bare(block.get("name")) not in ores or block.get("diggable") is False or block.get("harvest_tool_ok") is False:
            raise Replan("未再次确认覆盖矿道矿面及工具，停止开采")
        self.preserve_pick()
        pos = list(cell)
        with track_local_mutation(ex, state, cell, dimension=self.scope[0]):
            receipt = ex.dig(pos, collect=True, stop_on=("hurt", "death"), retries=0)
        yield rec("dig", receipt, pos=pos, collect=True)
        if receipt.get("interrupted_by") or receipt.get("dimension_changed") or receipt.get("warning"):
            raise Replan("覆盖矿道采收中断或工具变化")
        if block_cell(self.check_stance()["pos"]) != origin or mining_name(ex, cell, force=True) not in _AIR:
            raise Replan("未确认采收后的原站位及矿面净空")
        self.air.add(cell)
        state.refresh_inventory(ex.client)

    def prospect(self, *, ores, drop, target, allowed_picks, steps, min_y, on_landing=None):
        ex, state = self.ex, self.state
        ore_types = sorted(ores)
        for step in range(steps + 1):
            st = self.check_stance()
            origin = block_cell(st["pos"])
            if not (self.from_shelter and step == 0):
                state.refresh_inventory(ex.client)
                if state.count(drop) >= target:
                    return
                observed = ex.client.find_blocks(types=ore_types, radius=6, limit=12).get("blocks") or ()
                for row in sorted(observed, key=lambda row: eye_to_block_dist(st, row["pos"])):
                    yield from self._mine_ore(st, block_cell(row["pos"]), ores=ores, allowed_picks=allowed_picks)
                    if state.count(drop) >= target:
                        return
            if (step == steps or origin[1] <= min_y or not (yield from self._step(st, allowed_picks=allowed_picks))):
                break
            if on_landing is not None:
                on_landing()
        if state.count(drop) == 0:
            raise EnvBlocked("当前矿道没有可安全开凿的覆盖阶梯或矿面", missing_predicate=COVERED_MINING_STAIR,
                             searched_volume="当前覆盖矿道及四向下阶网格", wake_on="cell_or_inventory_changed")
