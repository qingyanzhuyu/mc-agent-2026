"""Bounded local acquisition for inexpensive side-advancement materials."""
from math import dist
from time import monotonic

from ..cardhit import card_hit
from ..runtime import Replan
from .base import Param, Skill
from .camp_plan import full_without_pickup_stack
from .combat_control import check_preempted, dry_combat_stance, hostile_near
from .enchant import (
    _COW_OBSERVATION_TYPES, _COW_RADIUS, _COW_SCAN_RADIUS, _COW_SIGHTING_S, _harvest_cow_leather, _seen_cows,
)
from .field import scan_entities
from .mine_shelter import _boundary_open, _picks, check_mine_seals
from .night_shelter import mine_side_trip_seals, safe_for_night_work, shelter_at_stance
from .ore_ledger import (
    IRON_OR_BETTER_PICK_ORDER, REDSTONE_STOCK_TARGET, mine_reachable_ores_and_record,
    query_harvestable_memo_ores, walk_dry_ore_route,
)
from .registry import register
from .side_tunnel import SEALED_TUNNEL_STEPS, sealed_tunnel_toward
from .sightline import DIG_EYE_REACH, block_cell, block_center, eye_to_block_dist
from .world_memo import CATEGORY_BLOCKS, memo_for

_COW_ANCHOR_KINDS = ("cow", "cow_flock")
_ORE_RADIUS = 6.0  # Same bounded, dry ore sweep as gather_enchant_lapis.
_REDSTONE_RADIUS = 48.0  # C-1532: memo redstone up to 48 away may still be worth one sealed tunnel.
_NO_COWS = "近场无可复核的成年牛或已知牛群"


def _safe_local_stance(state, st):
    return (state.world_scope()[0] == "overworld" and st.get("pos") and st.get("on_ground") is True
            and safe_for_night_work(state, st, clear_dist=8.0))


def _safe_sealed_ore_stance(state, st, shelter):
    return (shelter.get("kind") == "mine" and shelter.get("cap") and state.is_in_sealed_shelter()
            and st.get("on_ground") is True and dry_combat_stance(st)
            and safe_for_night_work(state, st, clear_dist=8.0))


def _leather_blocker(state, st):
    if state.inventory_dirty:
        return "需要已确认的背包"
    if (shelter_at_stance(state, st) is not None or not _safe_local_stance(state, st)
            or not dry_combat_stance(st) or hostile_near(st)):
        return "需要主世界安全干燥的落地站位"
    if full_without_pickup_stack(state, ("leather",)):
        return "背包没有皮革的拾取空间"
    return ""


def _remembered_cows_nearby(state, origin):
    # A landmark only pays for one local re-observation, never a blind walk.
    scans = tuple(scan for scan in state.recent_entity_observations(after=monotonic() - _COW_SIGHTING_S)
                  if not scan.types or scan.types & _COW_OBSERVATION_TYPES)
    for x, y, z in memo_for(state).entity_landmark_positions(_COW_ANCHOR_KINDS, dimension="overworld"):
        pos = (x + 0.5, y, z + 0.5)
        if (abs(y - origin[1]) <= 2 and dist(origin, pos) <= _COW_RADIUS
                and not any(dist(pos, scan.origin) <= scan.radius for scan in scans)):
            return True
    return False


@register
class GatherLeather(Skill):
    name = "gather_leather"
    description = "复核近场已观察的成年牛，沿安全干地收集皮革"
    goal = "acq:leather"
    params = {"count": Param(int, "背包皮革目标总数", default=4, min=1, max=4)}

    @classmethod
    def blocked(cls, state):
        if state.count("leather") >= cls.params["count"].max:
            return "皮革库存已足"
        st = state.snapshot()
        if reason := _leather_blocker(state, st):
            return reason
        origin = st["pos"]
        return "" if _seen_cows(state, origin) or _remembered_cows_nearby(state, origin) else _NO_COWS

    def can_start(self, state):
        return state.count("leather") < self.args["count"] and not self.blocked(state)

    def run(self, ex, state):
        st = state.refresh_status(ex.client, max_age_s=0)
        scope, epoch = state.world_scope(), ex._preempt_epoch
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        needed, before = self.args["count"], state.count("leather")
        if before >= needed:
            return
        if reason := _leather_blocker(state, st):
            raise Replan(reason)
        cows = _seen_cows(state, st["pos"])
        if not cows and _remembered_cows_nearby(state, st["pos"]):
            scan = scan_entities(ex, state, "cow", radius=_COW_SCAN_RADIUS)
            if not scan["ready"] or state.world_scope() != scope:
                raise Replan("复核已知牛群时世界尚未就绪或已变化")
            st = state.snapshot()
            if reason := _leather_blocker(state, st):
                raise Replan(reason)
            cows = _seen_cows(state, st["pos"])
        check_preempted(ex, state, epoch)
        if not cows:
            raise Replan(_NO_COWS)
        yield from _harvest_cow_leather(ex, state, cows, needed)
        gained = state.count("leather") - before
        if gained > 0:
            card_hit("C-1254", "沿干地从已复核的成年牛收集皮革入包")
        if before + gained < needed:
            raise Replan("近场牛群未能安全补齐皮革库存")


class _GatherLocalOre(Skill):
    item: str
    category: str
    excluded_block = None
    unavailable: str
    radius = _ORE_RADIUS
    allow_sealed_mine = False
    approach_steps = 0

    @classmethod
    def _ores(cls, state, st):
        if state.inventory_dirty:
            return ()
        shelter = shelter_at_stance(state, st)
        if shelter is None:
            if not _safe_local_stance(state, st):
                return ()
        elif not (cls.allow_sealed_mine and _safe_sealed_ore_stance(state, st, shelter)):
            return ()
        ores = query_harvestable_memo_ores(state, (cls.category,), origin=st, max_dist=cls.radius)
        return ores if cls.excluded_block is None else [ore for ore in ores if ore[0] != cls.excluded_block]

    @classmethod
    def blocked(cls, state):
        if state.count(cls.item) >= cls.params["count"].max:
            return "矿物库存已足"
        return "" if cls._ores(state, state.snapshot()) else cls.unavailable

    def can_start(self, state):
        return state.count(self.item) < self.args["count"] and not self.blocked(state)

    def _open_approach(self, ex, state, *, st, shelter, origin, candidates):
        """Bring a farther memo ore into sweep reach before giving up (subclasses opt in)."""
        yield from ()
        return False

    def _stock_reached(self, state):
        """Record that this stock covers the downstream side goals (subclasses opt in)."""
        yield from ()

    def run(self, ex, state):
        st = state.refresh_status(ex.client, max_age_s=0)
        scope, epoch = state.world_scope(), ex._preempt_epoch
        state.refresh_inventory(ex.client)
        self._approach_left = self.approach_steps
        self._approach_progress = False
        needed, stock = self.args["count"], state.count(self.item)
        initial_stock = stock
        if stock >= needed:
            return
        candidates = self._ores(state, st)
        if not candidates:
            raise Replan(self.unavailable)
        origin = block_cell(st["pos"])
        shelter = shelter_at_stance(state, st) if self.allow_sealed_mine else None
        seals = mine_side_trip_seals(state, st) if shelter is not None else ()
        if shelter is not None and not check_mine_seals(ex, state, shelter):
            raise Replan("红石顺采前未能确认矿道封口")

        def preserves_enclosure(cell, _name):
            return (_safe_sealed_ore_stance(state, state.st, shelter)
                    and not _boundary_open(ex, cell, shelter["work_air"])[1])

        while candidates:
            check_preempted(ex, state, epoch)
            if state.world_scope() != scope:
                raise Replan("近场采矿期间世界已变化")
            picks = None
            if shelter is not None:
                picks = _picks(state, shelter["exit_pick_uses"] + 1, IRON_OR_BETTER_PICK_ORDER)
                if not picks:
                    raise Replan("红石顺采须保留打开矿道封口的镐耐久")
            for step in mine_reachable_ores_and_record(
                ex, state, candidates=candidates, eligible_ores=CATEGORY_BLOCKS[self.category],
                allow_step=True, step_radius=self.radius, max_mine=1, collect_on_dig=self.item, dig_reason=self.name,
                excluded=seals, allowed_treads=None if shelter is None else shelter["mine_cells"],
                allowed_picks=picks, dig_guard=None if shelter is None else preserves_enclosure,
            ):
                if self.allow_sealed_mine and step["op"] == "dig" and (step["result"] or {}).get("dug"):
                    if shelter is not None:
                        card_hit("C-1345", "保留封口，沿已核验矿道顺采台账红石")
                    elif dist(st["pos"], block_center(step["pos"])) > _ORE_RADIUS:
                        card_hit("C-1345", "从旧六格范围外的已知矿面顺采红石")
                yield step
            current = state.count(self.item)
            if current <= stock:
                if (yield from self._open_approach(
                    ex, state, st=st, shelter=shelter, origin=origin, candidates=candidates,
                )):
                    self._approach_progress = True
                    fresh = state.snapshot()
                    if not fresh.get("pos"):
                        break
                    st, origin = fresh, block_cell(fresh["pos"])
                    candidates = self._ores(state, st)
                    if candidates:
                        continue
                break
            card_hit("C-1254", f"沿近场核验干路从记忆矿点顺采 {self.item} 入包")
            if current >= needed:
                yield from self._stock_reached(state)
                return
            stock, st = current, state.snapshot()
            if not st.get("pos") or block_cell(st["pos"]) != origin:
                break  # Do not turn a verified drift into a new search origin.
            candidates = self._ores(state, st)
        if getattr(self, "_approach_progress", False) and state.count(self.item) <= initial_stock:
            # A bounded tunnel/move batch advanced; the next dispatch starts from the new tread
            # instead of burning a 0 s failure on the same unreachable memo point.
            return
        raise Replan(f"近场已知矿点未能安全补齐 {self.item} 库存")


@register
class GatherRedstone(_GatherLocalOre):
    name = "gather_redstone"
    description = "先顺采已观察红石，再由封口矿道修短支道补记忆矿点"
    goal = "acq:redstone"
    params = {"count": Param(int, "背包红石目标总数", default=REDSTONE_STOCK_TARGET, min=1, max=12)}
    item = "redstone"
    category = "redstone_ore"
    radius = _REDSTONE_RADIUS
    allow_sealed_mine = True
    approach_steps = SEALED_TUNNEL_STEPS
    unavailable = "近场无可安全顺采的已知红石矿"

    def _stock_reached(self, state):
        hit = (f"本号红石库存已达 {state.count('redstone')} 个（目标 {self.args['count']}），"
               f"指南针/靶子/合成器等共用，不再为同一缺口重复补")
        card_hit("C-1532", hit)
        yield from ()

    def _open_approach(self, ex, state, *, st, shelter, origin, candidates):
        if self._approach_left <= 0:
            return False
        if shelter is not None:
            moved = yield from sealed_tunnel_toward(
                ex, state, shelter, st, candidates, steps=self._approach_left, max_reach=self.radius,
            )
            if moved:
                self._approach_left = 0
            return moved
        target = min((cell for _name, cell in candidates), key=lambda cell: eye_to_block_dist(st, cell))
        if eye_to_block_dist(st, target) <= 18.0:
            return False  # Already inside the sweep's own 20-block dry step budget.
        walked = yield from walk_dry_ore_route(
            ex, state, target, reach=DIG_EYE_REACH, max_radius=self.radius, require_pickup=True,
        )
        if walked:
            self._approach_left = 0
            card_hit("C-1532", f"沿已核验干路走到 {self.radius:g} 格内记忆红石矿旁再顺采")
        return walked


@register
class GatherCoal(_GatherLocalOre):
    name = "gather_coal"
    description = "沿近场核验干路顺采已观察的煤矿"
    goal = "acq:coal"
    params = {"count": Param(int, "背包煤炭目标总数", default=1, min=1, max=2)}
    item = "coal"
    category = "coal_ore"
    unavailable = "近场无可安全顺采的已知煤矿"


@register
class GatherRawCopper(_GatherLocalOre):
    name = "gather_raw_copper"
    description = "沿近场核验干路顺采已观察的铜矿"
    goal = "acq:raw_copper"
    params = {"count": Param(int, "背包粗铜目标总数", default=2, min=1, max=2)}
    item = "raw_copper"
    category = "copper_ore"
    excluded_block = "raw_copper_block"
    unavailable = "近场无可安全顺采的已知铜矿"
