"""Daylight-only opportunistic loot from observed Overworld structures."""
from __future__ import annotations

import math
from itertools import product
from time import monotonic, sleep
from typing import NamedTuple
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import CONTACT_FIRE_BLOCKS, Replan
from . import nav, sightline
from .base import Skill, failure, rec
from .camp_plan import _PLAIN_STACK_FIELDS, empty_slot_count
from .combat_control import check_interrupted
from .declutter import drop_junk_in_place, select_junk
from .field import LocalMoveMiss, _drop_name, _has_silk_touch, equip_item, scan_blocks, settle_local_status
from .items import PICKAXE_ORDER, bare
from .mine_return import is_in_known_mine
from .night_shelter import is_night_shelter_window, safe_for_night_work
from .observations import observe_block, refresh_inventory
from .registry import register
from .safety_escape import EmergencyEscape
from .structure_loot_golem import gather_golem_iron
from .voxel_cache import get_cached_blocks
from .windows import _receipt_inventory_full, is_storage_window, window_section, window_view
from .world_memo import BED_BLOCKS, memo_for

_SITE_RANGE = {"village": 32, "ruined_portal": 24}
RUINED_PORTAL_CHEST_LOOTED = "ruined_portal_chest_looted"
RUINED_PORTAL_LOOTED = "ruined_portal_frame_looted"
_LEGACY_PORTAL_CHEST_LOOTED = "ruined_portal_looted"  # Older checkpoints only confirmed the chest search.
_PICK_TIERS = {"gold_block": PICKAXE_ORDER[:3], "crying_obsidian": PICKAXE_ORDER[:2]}
STOP_ON = ("hurt", "death")
_LOCAL_MISS = {
    "path_not_found", "unreachable", "stalled", "stalled_early", "timeout", "move_timeout", "not_loaded",
    "target_solid", "target_unloaded", "out_of_range", "out_of_reach", "cannot_interact", "no_window",
    "window_timeout", "window_closed", "protected_region", "dig_unconfirmed", "nothing_to_dig", "undiggable",
}
_HAZARDS = CONTACT_FIRE_BLOCKS | {"lava", "flowing_lava", "void_air", "magma_block", "cactus", "powder_snow"}
_FACES = ((0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))
_VALUABLES = (
    "diamond", "iron_ingot", "obsidian", "crying_obsidian", "flint_and_steel", "gold_ingot", "emerald",
    "iron_block", "gold_block", "bucket", "golden_apple", "enchanted_golden_apple", "bread", "apple",
    "book", "enchanted_book", "saddle", "torch", "shield", "iron_nugget", "gold_nugget", "raw_iron", "coal",
    "iron_horse_armor", "golden_horse_armor", "diamond_horse_armor", "bow", "crossbow",
)
_TREASURE = frozenset({"obsidian", "diamond", "emerald", "flint_and_steel", "enchanted_book"})
_GEAR = ("_helmet", "_chestplate", "_leggings", "_boots", "_sword", "_axe", "_pickaxe", "_shovel", "_hoe")
_NONSTACKABLE_LOOT = {
    "flint_and_steel", "enchanted_book", "saddle", "shield", "bow", "crossbow",
    "iron_horse_armor", "golden_horse_armor", "diamond_horse_armor",
}
_LOOT_STACK_LIMITS = {item: 16 if item == "bucket" else 64
                      for item in _VALUABLES if item not in _NONSTACKABLE_LOOT}
_NO_LOOT_ROOM = "背包装不下结构物资"


def _is_treasure(item):
    return item in _TREASURE or item.endswith("_armor_trim_smithing_template")


class _Site(NamedTuple):
    kind: str
    cell: sightline.Cell

    @property
    def chunk(self):
        size = 32 if self.kind == "village" else 16
        return self.kind, self.cell[0] // size, self.cell[2] // size

    def same_area(self, other):
        # Landmarks for one structure can span coarse chunk boundaries.
        if self.kind != other.kind:
            return False
        if self.chunk == other.chunk:
            return True
        distance = math.dist(self.cell, other.cell)
        if distance <= (32 if self.kind == "village" else 12):
            return True
        if self.kind == "village" and distance <= 64:
            card_hit("C-1097", "相距 32–64 格的村庄地标共享搜刮暂避")
            return True
        return False


def _portal_loot_sites(memo, *, include_chests, include_frames=True):
    kinds = (RUINED_PORTAL_LOOTED,) if include_frames else ()
    if include_chests:
        kinds += (RUINED_PORTAL_CHEST_LOOTED, _LEGACY_PORTAL_CHEST_LOOTED)
    return [_Site("ruined_portal", cell) for kind in kinds for cell in memo.landmarks(kind)]


_visits: WeakKeyDictionary = WeakKeyDictionary()


def _available_site(state, st):
    memo, origin, now = memo_for(state), sightline.feet_pos(st), monotonic()
    visits = _visits.get(state, {})
    looted_portals = _portal_loot_sites(memo, include_chests=True)
    best, nearest = None, math.inf
    for kind, radius in _SITE_RANGE.items():
        for cell in memo.landmarks(kind):
            site = _Site(kind, cell)
            if kind == "ruined_portal" and any(site.same_area(prior) for prior in looted_portals):
                continue
            if abs(cell[1] - origin[1]) > 8:
                continue
            distance = math.dist(origin, sightline.block_center(cell))
            if distance <= radius and distance < nearest and not any(
                until > now and site.same_area(prior) for prior, until in visits.items()
            ):
                best, nearest = site, distance
    return best


def _can_receive_loot(state):
    if empty_slot_count(state) != 0:
        return True
    # A full bag can still accept a vanilla chest item into a compatible stack (§4.9).
    return any(
        isinstance(stack, dict) and stack.keys() <= _PLAIN_STACK_FIELDS
        and type(count := stack.get("count")) is int
        and 0 < count < _LOOT_STACK_LIMITS.get(bare(stack.get("name")), 0)
        for stack in state.inventory.get("items") or ()
    ) or bool(select_junk(state, aggressive=True))  # Preserve in-place room-making for chest treasure.


def _loot_safety_pending(state, st, *, ruined_portal=False):
    if ruined_portal:
        return state.get_active_escape() or EmergencyEscape._has_active_hazard(state, st)
    return state.safety_intent or state.get_active_escape() or state.get_in_wall() is not None


def _safe(state, st, *, grounded=True, min_hp=14):
    day = st.get("is_day")
    if day is None and type(tick := st.get("time_of_day")) in (int, float) and math.isfinite(tick):
        day = not state.config.night_start <= tick % 24000 < state.config.night_end
    return (day is True and not is_night_shelter_window(st) and bare(st.get("dimension")) == "overworld"
            and st.get("ready") is True and st.get("alive") is True and st.get("pos")
            and st.get("health") is not None and (not grounded or st.get("on_ground") is True)
            and not (state.has_contact_fire(st) or st.get("held_controls") or st.get("is_sleeping"))
            and safe_for_night_work(state, st, clear_dist=16.0, min_hp=min_hp))


def _surface(state, st, *, ruined_portal=False):
    return (_safe(state, st) and not _loot_safety_pending(state, st, ruined_portal=ruined_portal)
            and st["pos"][1] >= 58 and not state.is_in_sealed_shelter()
            and not is_in_known_mine(state, st["pos"]))


def _local_miss(exc):
    code, extra = failure(exc)
    return ((isinstance(exc, LocalMoveMiss) or code in _LOCAL_MISS)
            and not extra.get("dimension_changed") and "抢占" not in str(exc))


def _adjacent(cell):
    x, y, z = cell
    return tuple((x + dx, y + dy, z + dz) for dx, dy, dz in _FACES)


def _dry_neighbors(ex, cell):
    adjacent = _adjacent(cell)
    blocks = get_cached_blocks(ex, adjacent, force=True)
    for pos in adjacent:
        block = blocks.get(pos, {})
        if not (name := bare(block.get("name"))) or name in _HAZARDS or nav._wet_block(block):
            return False
    roof = bare(blocks[adjacent[0]]["name"])
    return roof not in nav._UNSAFE_ROOF_BLOCKS and not roof.endswith("_concrete_powder")


class _LootTrip:
    def __init__(self, ex, state, site, st, *, support=nav._HOP_SUPPORT):
        self.ex, self.state, self.site = ex, state, site
        self.support = support
        self.scope = state.world_scope()
        self.epoch, self.hurt_at = ex._preempt_epoch, state.last_hurt_at
        self.session = (state.connection_epoch, getattr(ex.client, "token", None))
        self.hp = st["health"]
        self.deadline = monotonic() + 50
        self.gained = False

    def owns_actions(self):
        state = self.state
        return (state.world_scope() == self.scope
                and (state.connection_epoch, getattr(self.ex.client, "token", None)) == self.session
                and self.ex._preempt_epoch == self.epoch
                and not _loot_safety_pending(state, state.st, ruined_portal=self.site.kind == "ruined_portal"))

    def status(self, *, grounded=True, min_hp=14):
        st = self.state.refresh_status(self.ex.client, max_age_s=0)
        self.check_status(st, grounded=grounded, min_hp=min_hp)
        return st

    def check_status(self, st, *, grounded=True, min_hp=14):
        if (not self.owns_actions() or self.state.last_hurt_at > self.hurt_at
                or not _safe(self.state, st, grounded=grounded, min_hp=min_hp) or st["health"] < self.hp):
            raise Replan("结构搜刮安全条件变化，停止支线")
        self.hp = st["health"]
        if monotonic() >= self.deadline:
            raise Replan("结构搜刮已达时间上限")

    def scan(self, names, limit, *, radius=None):
        st = self.status()
        portal = self.site.kind == "ruined_portal"
        if radius is None:
            extent = 12 if portal else 32
            radius = min(36, math.ceil(math.dist(sightline.feet_pos(st), sightline.block_center(self.site.cell)) + extent)) if portal else 24
        else:
            extent = radius
        obs = scan_blocks(self.ex, self.state, names, radius=radius, limit=limit, verify=False)
        if not obs["ready"] or not self.owns_actions():
            raise Replan("结构扫描时世界未就绪或动作被抢占")
        return {cell: block["name"] for block in obs["blocks"]
                if block["name"] in names and math.dist(self.site.cell, cell := sightline.block_cell(block["pos"])) <= extent}

    def move(self, point, *, rng=0, timeout=7):
        ex, state = self.ex, self.state
        st = self.status()
        cell = sightline.block_cell(point)
        if (not -3.1 <= point[1] - st["pos"][1] <= 4
                or not nav._dry_stance(get_cached_blocks(ex, nav._hop_stance(cell), force=True), cell,
                                       shore=True, support=self.support)):
            raise LocalMoveMiss("结构搜刮目标未确认安全落脚")
        if self.status()["pos"] != st["pos"]:
            raise LocalMoveMiss("结构搜刮移动前站位变化")
        result = ex.move_to(pos=list(point), rng=rng, timeout=timeout, retries=0, stop_on=STOP_ON)
        yield rec("move_to", result, pos=list(point))
        check_interrupted(result)
        settle_local_status(ex, state)
        return self.status()

    def reach(self, st, cell, reach):
        return sightline.can_reach_block(self.ex, st, cell, reach=reach, reject_waterlogged=True)

    def approach(self, cell, reach):
        st = self.status()
        if self.reach(st, cell, reach):
            return True
        x, y, z = cell
        origin = sightline.feet_pos(st)
        candidates = sorted(((x + dx, y + dy, z + dz) for dx, dz, dy in product(range(-2, 3), range(-2, 3), (0, -1, 1))
                             if (dx or dz) and abs(y + dy - origin[1]) <= 4),
                            key=lambda c: math.dist(origin, nav._hop_center(c)))
        missed = False
        for offset in range(0, min(24, len(candidates)), 8):
            group = candidates[offset:offset + 8]
            blocks = get_cached_blocks(self.ex, [p for c in group for p in nav._hop_stance(c)])
            for c in group:
                point = nav._hop_center(c)
                if not nav._dry_stance(blocks, c, shore=True, support=self.support) or not self.reach(point, cell, reach):
                    continue
                if missed:
                    card_hit("C-1121", "搜刮首选站位未到达可交互位置，改走下一处干燥站位")
                try:
                    after = yield from self.move(point)
                except (ApiError, Replan) as exc:
                    if not _local_miss(exc):
                        raise
                    yield rec("loot_approach_skip", pos=list(c), error_code=failure(exc)[0])
                else:
                    if self.reach(after, cell, reach):
                        return True
                missed = True
        return False

    def owned(self, cell, name):
        memo = memo_for(self.state)
        camp = memo.get_camp() or {}
        if name == "chest":
            owned = {tuple(p) for p in (camp.get("chest"), *(camp.get("chests") or {}).values()) if p}
            if cell in owned:
                return True
            if owned.intersection(_adjacent(cell)[2:]):
                # A double chest can expose the camp half from the other block.
                block = observe_block(self.ex, cell, force=True)
                return (block.get("properties") or {}).get("type") != "single"
        elif name in BED_BLOCKS:
            if bed := camp.get("bed"):
                bed_cell = tuple(bed)
                if cell == bed_cell or bed_cell in _adjacent(cell)[2:]:
                    return True
            if memo.is_respawn_bed_cell(cell):
                card_hit("C-1097", "结构搜刮跳过已绑定的重生床格")
                return True
        elif name == "blast_furnace" and (furnace := camp.get("furnace")):
            return cell == tuple(furnace)
        return False

    def loot_chest(self, cell, *, priority=None, prepare=None):
        """Return (drained, inventory_full). A priority list permits taking every item."""
        state = self.state
        reach = sightline.STATION_EYE_REACH
        if not (yield from self.approach(cell, reach)) or self.owned(cell, "chest"):
            return False, False
        if prepare is not None and not (yield from prepare(cell)):
            return False, False
        target = {"pos": list(cell)}
        counts = yield from self._chest_counts(cell, target, reach)
        if counts is None:
            return False, False
        items = [item for item in (_VALUABLES if priority is None else priority) if item in counts]
        items.extend(sorted(item for item in counts.keys() - items
                            if priority is not None or _is_treasure(item) or item.endswith(_GEAR)))
        if not items:
            return not counts, False
        requested = {item: counts[item] for item in items}
        pending = {item: n for item, n in requested.items() if _is_treasure(item)}
        initially_full = bool(pending) and empty_slot_count(state) == 0
        if not initially_full:
            result, gains = yield from self._take_chest(target, requested, priority)
            if not _receipt_inventory_full(result):
                return all(gains.get(item, 0) >= n for item, n in counts.items()), False
            if not pending:
                return False, True
            taken = {item: max(0, gains[item]) for item in pending}
            done = result.get("done")
            if isinstance(done, list):
                for step in done:
                    if isinstance(step, dict) and isinstance(took := step.get("took"), dict):
                        for item, n in took.items():
                            if item in taken and type(n) is int:
                                taken[item] = max(taken[item], n)
            pending = {item: n - taken[item] for item, n in pending.items() if taken[item] < n}
            if not pending:
                return False, True
        card_hit("C-1121", "结构箱仍有未取的高价值物品，尝试就地腾一格")
        yield from drop_junk_in_place(self.ex, state, target_slots=1, aggressive=True, stop_on=STOP_ON)
        if not initially_full and empty_slot_count(state) == 0:
            return False, True  # Do not retry a rejected take without freeing space.

        counts = yield from self._chest_counts(cell, target, reach)
        if counts is None:
            return False, True
        # §4.9: take only observed leftovers, never the already committed portion.
        requested = {item: min(n, counts[item]) for item, n in pending.items() if item in counts}
        if not requested:
            return not counts, False
        result, gains = yield from self._take_chest(target, requested, priority)
        full = _receipt_inventory_full(result)
        return not full and all(gains.get(item, 0) >= n for item, n in counts.items()), full

    def _chest_counts(self, cell, target, reach):
        if not self._can_open_chest(cell, reach):
            return None
        view = yield from window_view(self.ex, target, retries=0)
        check_interrupted(view)
        if not is_storage_window(view, "chest"):
            return None
        counts = {}
        for row in window_section(view, "container"):
            item, count = bare(row.get("name")), row.get("count")
            if item and type(count) is int and count > 0:
                counts[item] = counts.get(item, 0) + count
        if counts:
            refresh_inventory(self.ex, self.state)
            if not self._can_open_chest(cell, reach):
                return None
        return counts

    def _can_open_chest(self, cell, reach):
        st = self.status()
        return (not self.owned(cell, "chest") and bare(observe_block(self.ex, cell, force=True).get("name")) == "chest"
                and self.reach(st, cell, reach))

    def _take_chest(self, target, requested, priority):
        ex, state = self.ex, self.state
        before = {item: state.count(item) for item in requested}
        ops = [{"op": "take", "from": "container", "item": item, "count": n} for item, n in requested.items()]
        try:
            result = ex.window_act(target, ops, stop_on=STOP_ON, retries=0)
        except (ApiError, Replan) as exc:
            code, extra = failure(exc)
            if code != "inventory_full" and not _local_miss(exc):
                raise
            # §4.9 can commit a prefix. Observe the inventory, never replay the batch.
            result = {**extra, "error_code": code, "inventory_full": code == "inventory_full"}
        yield rec("window_act", result, target=target)
        check_interrupted(result)
        self.status()
        refresh_inventory(ex, state)
        gains = {item: state.count(item) - n for item, n in before.items()}
        if any(n > 0 for n in gains.values()):
            self.gained = True
            if priority is None:
                card_hit("C-305", f"{self.site.kind} 箱子实收高价值物资")
            else:
                if gains.get("obsidian", 0) > 0:
                    card_hit("C-989", "废弃门箱子拿到黑曜石")
                if any(gains.get(item, 0) > 0 for item in ("flint", "flint_and_steel", "fire_charge")):
                    card_hit("C-989", "废弃门拿到燧石或打火石或火焰弹")
        return result, gains

    def pickup(self, item, before, origin, *, authorize=None):
        ex, state = self.ex, self.state
        for poll in range(3):
            st = self.status()
            refresh_inventory(ex, state)
            if state.count(item) > before:
                return True
            for row in ex.client.get_entities(radius=8, types=["item"]).get("entities") or ():
                if _drop_name(row) != item or not row.get("pos"):
                    continue
                pos = sightline.point3(row["pos"])
                if math.dist(origin, pos) > 4 or math.dist(sightline.feet_pos(st), pos) > 7:
                    continue
                cell = sightline.block_cell(pos)
                if not _dry_neighbors(ex, cell) or (authorize is not None and not authorize()):
                    continue
                yield from self.move(nav._hop_center(cell), rng=0.2, timeout=4)
                refresh_inventory(ex, state)
                return state.count(item) > before
            if poll < 2:
                sleep(0.15)  # §3.5: a just-broken block's drop may not have spawned yet.
        return False

    def mine(self, cell, name, drop, picks):
        ex, state = self.ex, self.state
        if empty_slot_count(state) == 0 or self.owned(cell, name):
            return False
        tool = next((item for item in picks if state.count(item)), None)
        if picks and tool is None:
            return False
        if not _dry_neighbors(ex, cell):
            if name in _PICK_TIERS:
                card_hit("C-305", f"{name} 六面未确认干燥，跳过采掘")
            return False
        reach = 4.0  # Stay within even the local gateway's closer dig auto-approach threshold.
        if not (yield from self.approach(cell, reach)):
            return False
        if tool:
            yield from equip_item(ex, state, tool)
        elif name == "bookshelf" and _has_silk_touch(state.refresh_inventory(ex.client).get("held")):
            return False
        st = self.status()
        x, y, z = cell
        if (self.owned(cell, name) or nav.overlaps_player_aabb(st["pos"], (x, y + 1, z))
                or not _dry_neighbors(ex, cell) or not self.reach(st, cell, reach)):
            return False
        if name in BED_BLOCKS and any(
            nav.overlaps_player_aabb(st["pos"], (bx, by + 1, bz))
            and bare(observe_block(ex, (bx, by, bz), force=True).get("name")) == name
            for bx, by, bz in _adjacent(cell)[2:]
        ):
            return False  # Breaking either half would remove our standing surface.
        block = observe_block(ex, cell, force=True)
        if bare(block.get("name")) != name or block.get("diggable") is False or (picks and block.get("harvest_tool_ok") is False):
            return False
        before = state.count(drop)
        result = ex.dig(list(cell), collect=False, stop_on=STOP_ON, retries=0)
        yield rec("dig", result, pos=list(cell))
        check_interrupted(result)
        try:
            if (yield from self.pickup(drop, before, sightline.block_center(cell))):
                self.gained = True
                card_hit("C-305", f"{self.site.kind} 实收 {drop}")
        except (ApiError, Replan) as exc:
            if not _local_miss(exc):
                raise
            yield rec("loot_pickup_skip", pos=list(cell), error_code=failure(exc)[0])
        return bare(result.get("dug")) == name

    def mine_candidates(self, names, needed, drop=None, picks=(), *, single_block=False):
        if not needed() or (picks and not any(self.state.count(pick) for pick in picks)):
            return
        for cell, name in self.scan(names, 3).items():
            if not needed():
                break
            try:
                dug = yield from self.mine(cell, name, drop or name, picks)
                if single_block and dug:
                    return
            except (ApiError, Replan) as exc:
                if not _local_miss(exc):
                    raise
                yield rec("loot_dig_skip", pos=list(cell), error_code=failure(exc)[0])


@register
class LootStructure(Skill):
    name = "loot_structure"
    goal = "bonus:structure_loot"
    description = "白天安全时顺路搜刮村庄或废弃传送门"
    verified = "offline"
    cooldown_s = 300.0
    _site: _Site | None = None

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        if not _surface(state, st):
            return "搜刮只在白天安全地表进行"
        if _available_site(state, st) is None:
            return "无可搜刮的近场结构"
        if not _can_receive_loot(state):
            card_hit("C-1116", "满包且不能叠放或清包，跳过结构搜刮派发")
            return _NO_LOOT_ROOM
        return ""

    @property
    def attempted_scope(self):
        return f"{self.goal}:{self._site.chunk}" if self._site else self.goal

    def run(self, ex, state):
        st = state.snapshot()
        self._site = site = _available_site(state, st) if _surface(state, st) else None
        if site is None:
            raise Replan("没有安全可搜刮的近场结构")
        visits = _visits.setdefault(state, {})
        trip = None
        try:
            st = state.refresh_status(ex.client, max_age_s=0)
            if not _surface(state, st) or _available_site(state, st) != site:
                raise Replan("结构搜刮起步条件变化")
            trip = _LootTrip(ex, state, site, st)
            refresh_inventory(ex, state)
            if not _can_receive_loot(state):
                card_hit("C-1116", "起步重读发现满包且无法收取，未扫描即冷却结构")
                raise Replan(_NO_LOOT_ROOM)
            chests = (cell for cell in trip.scan(("chest",), 24) if not trip.owned(cell, "chest"))
            for cell, _ in zip(chests, range(6)):
                try:
                    _, full = yield from trip.loot_chest(cell)
                    if full:
                        if trip.gained:
                            return
                        raise Replan(_NO_LOOT_ROOM)
                except (ApiError, Replan) as exc:
                    if not _local_miss(exc):
                        raise
                    yield rec("loot_chest_skip", pos=list(cell), error_code=failure(exc)[0])
            if empty_slot_count(state) != 0:
                if site.kind == "village":
                    yield from trip.mine_candidates(BED_BLOCKS, lambda: not any(state.count(bed) for bed in BED_BLOCKS),
                                                    single_block=True)
                    yield from trip.mine_candidates(("bookshelf",), lambda: state.count("book") < 3, "book")
                    yield from trip.mine_candidates(("blast_furnace",), lambda: not state.count("blast_furnace"),
                                                    "blast_furnace", PICKAXE_ORDER, single_block=True)
                    if (yield from gather_golem_iron(trip)):
                        trip.gained = True
                else:
                    for name, picks in _PICK_TIERS.items():
                        yield from trip.mine_candidates((name,), lambda: True, name, picks)
            if not trip.gained:
                raise Replan("结构搜刮未取得物资，暂避本结构 300 秒")
        finally:
            visits[site] = math.inf if trip is not None and trip.gained else monotonic() + self.cooldown_s
