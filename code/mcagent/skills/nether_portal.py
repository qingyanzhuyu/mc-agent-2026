"""Observe and complete a minimum Nether portal frame; cross using fresh landing evidence."""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
from math import dist

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .field import equip_item, is_placement_space, place_block, scan_blocks
from .items import AIR, PLACEABLE_BLOCKS, bare, best_pickaxe
from .mining_terrain import mining_block, mining_blocks, mining_name
from .nether_cast import cast_frame_cells, cast_space, dry_bank_routes, plan_cast_access, plan_shaped_cast
from .nether_cast_access import lava_anchors
from .nether_cast_pool import plan_pool_bottom, pool_bases
from .nether_cast_wall import clear_wall_inside, wall_backing
from .nether_mining import _obsidian_underground
from .nether_portal_site import (
    clear_cast_failure, plan_worksite, portal_failure, prepare_worksite, record_site_failure,
    site_cooling, worksite_candidates,
)
from .nether_site import (
    OBSIDIAN, PORTAL, SCAFFOLDS, _above, _approach, _cell, _center, _dimension, _ground,
    _hazard, _name, _near, _neighbors, _pos, _stable, _stable_block, _standable, _standing, _step_head,
    _walk, portal_igniter,
)
from .shelter_repair import BLAST_BLOCKS
from .sightline import block_center
from .surface_return import is_underground
from .survival_food import cooked_food_count, raw_meat_count
from .world_memo import memo_for

_HAND_SCAFFOLDS = frozenset({"dirt", *(b for b in PLACEABLE_BLOCKS if b.endswith("_planks"))})

_RING = ((1, 0), (2, 0), (0, 1), (3, 1), (0, 2), (3, 2), (0, 3), (3, 3), (1, 4), (2, 4))
_FRAME_LIMIT = 16
_POOL_RADIUS = 12
_POLL_LIMIT = 12
_PROTECTION_ARMOR = frozenset(
    f"{t}_{s}" for t in ("iron", "diamond", "netherite") for s in ("helmet", "chestplate", "leggings", "boots")
)
NETHER_FOOD_MIN = 4
# C-1564: the first touch only needs one crossing and an immediate return. Expedition
# food, blocks, shields and armor are not worth delaying the advancement; the fed bar
# and HP floor only need to survive the portal step and the walk back into the frame.
_ENTER_NETHER_ADVANCEMENT = "story/enter_the_nether"
_FIRST_TOUCH_MIN_FOOD = 6
_FIRST_TOUCH_MIN_HP = 10.0
_FIRST_TOUCH_HOSTILE_RADIUS = 3.0
# Standing in the nether-side gate teleports back after ~4-5 s; poll a little longer
# while staying inside the frame, without exploring or building a landing bunker.
_FIRST_TOUCH_RETURN_POLLS = 60
_FIRST_TOUCH_RETURN_SLEEP_S = 0.2
# C-1557: the crossing only needs enough blocks for the sill and a quick seal; the 3x3
# landing bunker still requires 20 carried blocks and builds only when that many remain.
NETHER_BLAST_BLOCK_MIN = 16
NETHER_FOOD_REQUIREMENT = f"nether_food>={NETHER_FOOD_MIN}"
NETHER_BLOCK_REQUIREMENT = f"cobblestone>={NETHER_BLAST_BLOCK_MIN}"


@dataclass(frozen=True)
class Frame:
    base: tuple[int, int, int]
    axis: str

    def at(self, u, v):
        x, y, z = self.base
        return x + (u if self.axis == "x" else 0), y + v, z + (u if self.axis == "z" else 0)

    @property
    def ring(self):
        return tuple(self.at(u, v) for u, v in _RING)

    @property
    def inside(self):
        return tuple(self.at(u, v) for u in (1, 2) for v in (1, 2, 3))


@dataclass(frozen=True)
class Entry:
    foot: tuple[int, int, int]
    route: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class BuildPlan:
    frame: Frame
    entry: Entry
    missing: int
    needs_scaffold: bool


def _entry_options(ex, start, foot, axis=None):
    if start == foot:
        yield Entry(foot, ())
        return
    if axis == "x":
        neighbors = [site for site in _neighbors(foot) if site[0] == foot[0]]
    elif axis == "z":
        neighbors = [site for site in _neighbors(foot) if site[2] == foot[2]]
    else:
        neighbors = _neighbors(foot)
    if abs(start[1] - foot[1]) > 1:
        return
    for x, _, z in neighbors:
        stand = (x, start[1], z)
        route = _approach(ex, start, stand)
        if route is not None and (foot[1] <= stand[1] or _name(ex, _above(_above(stand))) in AIR):
            yield Entry(foot, tuple(route))


def _find_activated_portal(ex, state, start):
    # C-1527: a surface build searches 32 m; an underground shaft keeps the short scan.
    found = scan_blocks(ex, state, PORTAL, radius=16 if is_underground(state) else 32, limit=8)  # card_hit: 无（只放大搜索半径常量）
    options = []
    seen = set()
    for block in found["blocks"]:
        x, y, z = block["pos"]
        axis = (block.get("properties") or {}).get("axis")
        for offset in range(3):
            foot = (x, y - offset, z)
            if foot in seen:
                continue
            seen.add(foot)
            if _name(ex, foot) == PORTAL and _standable(ex, foot, through_portal=True):
                options.extend(_entry_options(ex, start, foot, axis))
    return min(options, key=lambda entry: len(entry.route), default=None)


def _attachment(ex, pos, placed=()):
    return any(neighbor in placed or _stable(ex, neighbor)
               for neighbor in (*_neighbors(pos), _ground(pos), _above(pos)))


def _placement_order(ex, frame, stand):
    observed = {pos: _name(ex, pos) for pos in frame.ring}
    if any(name not in AIR | {OBSIDIAN} for name in observed.values()):
        return None
    if any(_name(ex, pos) not in AIR for pos in frame.inside):
        return None
    remaining = [pos for pos, name in observed.items() if name in AIR]
    if any(pos[::2] == stand[::2] or not _near(_center(stand), pos, radius=4.25) for pos in remaining):
        return None
    queue = []
    placed = set(frame.ring) - set(remaining)
    corners = tuple(frame.at(u, v) for u in (0, 3) for v in (0, 4))
    while remaining:
        pos = next((pos for pos in remaining if _attachment(ex, pos, placed)), None)
        if pos is not None:
            queue.append(("obsidian", pos))
        else:
            # A corner provides a reference face between otherwise disconnected ring sections.
            # Reclaim that same block immediately after attaching one permanent block.
            for corner in corners:
                if (_name(ex, corner) not in AIR or not _near(_center(stand), corner, radius=4.25)
                        or not _attachment(ex, corner, placed)):
                    continue
                pos = next((pos for pos in remaining if pos in (*_neighbors(corner),
                                                                  _above(corner), _ground(corner))), None)
                if pos is not None:
                    queue.extend((("support", corner), ("obsidian", pos), ("remove", corner)))
                    break
            if pos is None:
                return None
        placed.add(pos)
        remaining.remove(pos)
    return queue


def _material_scaffold(state, missing):
    if missing:
        if best_pickaxe(state) is None:
            # §8 1.3.11 ②：无合适工具时直接手持当前物品挖；无镐时优先选徒手可 100% 回收的泥土/木板。
            hand_ok = next(
                (item for item in PLACEABLE_BLOCKS if item in _HAND_SCAFFOLDS and item in SCAFFOLDS and state.count(item)),
                None,
            )
            if hand_ok is not None:
                return hand_ok
        return next((item for item in PLACEABLE_BLOCKS if item in SCAFFOLDS and state.count(item)), None)
    return None


def _candidate_plan(ex, state, frame, start):
    if start[1] not in (frame.base[1], frame.base[1] + 1):
        return None
    entries = [entry for u in (1, 2)
               for entry in _entry_options(ex, start, frame.at(u, 1), frame.axis)
               if start not in frame.inside and start not in frame.ring]
    for entry in sorted(entries, key=lambda option: len(option.route)):
        stand = entry.route[-1] if entry.route else start
        order = _placement_order(ex, frame, stand)
        if order is not None:
            return BuildPlan(frame, entry, sum(op == "obsidian" for op, _ in order),
                             any(op == "support" for op, _ in order))
    return None


def _frame_candidates(observed):
    evidence = Counter()
    for pos in observed:
        x, y, z = pos
        for u, v in _RING:
            evidence[Frame((x - u, y - v, z), "x")] += 1
            evidence[Frame((x, y - v, z - u), "z")] += 1
    for frame, count in islice(evidence.most_common(), _FRAME_LIMIT):
        if count < 2:
            break
        yield frame


def _new_frames(start):
    x, y, z = start
    for offset in (1, -1):
        for u in (1, 2):
            yield Frame((x - u, y, z + offset), "x")
            yield Frame((x + offset, y, z - u), "z")


def _choose_build_plan(ex, state, start, *, ruins_only=False):
    radius = 16 if is_underground(state) else 32  # card_hit: 无（只放大搜索半径常量）
    found = scan_blocks(ex, state, OBSIDIAN, radius=radius, limit=12)
    observed = {tuple(block["pos"]) for block in found["blocks"]}
    candidates = (_candidate_plan(ex, state, frame, start) for frame in _frame_candidates(observed)
                  if not site_cooling(state, "ruin", frame))
    missing = []
    for plan in candidates:
        if plan is None:
            continue
        if plan.missing <= state.count(OBSIDIAN) and (
                not plan.needs_scaffold or _material_scaffold(state, plan.missing)):
            return plan
        missing.append(plan.missing)
    if ruins_only:
        return None
    for frame in _new_frames(start):
        plan = _candidate_plan(ex, state, frame, start)
        if plan is None:
            continue
        if plan.missing <= state.count(OBSIDIAN) and (
                not plan.needs_scaffold or _material_scaffold(state, plan.missing)):
            return plan
        missing.append(plan.missing)
    if missing:
        need = min(missing)
        if state.count(OBSIDIAN) < need:
            raise Replan(f"已观察到安全门位，缺普通黑曜石：需 {need} 块，包内 {state.count(OBSIDIAN)} 块")
        raise Replan("缺可回收的门框支撑块，请补一块圆石等整块垫材")
    raise EnvBlocked("未确认可安全到达、建造并进入的门位",
                     missing_predicate="safe_portal_site",
                     searched_volume=f"{radius} 格，最多 8 个激活门、16 处残框及 8 处邻近新门位",
                     wake_on="chunk_moved")


def cast_scaffold(state):
    hand = next((item for item in PLACEABLE_BLOCKS if item in _HAND_SCAFFOLDS
                 and state.count(item) >= 24), None)
    if hand is not None or best_pickaxe(state) is None:
        return hand
    return next((item for item in PLACEABLE_BLOCKS if item in SCAFFOLDS and state.count(item) >= 24), None)


def _cast_entries(ex, start, frame, ring, *, pool):
    y = frame.base[1]
    feet = (frame.at(1, 1), frame.at(2, 1))
    if start in ring:
        return
    if start[1] in (y, y + 1):
        entries = [entry for foot in feet for entry in _entry_options(ex, start, foot, frame.axis)
                   if entry.foot != start and ring.keys().isdisjoint(entry.route)]
        for entry in sorted(entries, key=lambda entry: len(entry.route)):
            yield start, (), entry
    if not pool:
        return

    # The sill isn't solid yet. End the bank route beside the prospective doorway.
    goals = {}
    for foot in feet:
        for x, _, z in _neighbors(foot):
            if (frame.axis == "x" and x != foot[0]) or (frame.axis == "z" and z != foot[2]):
                continue
            for level in (y + 1, y):
                stand = (x, level, z)
                if level == start[1] and level != y + 1:
                    continue
                if (head := _step_head(stand, foot)) is None or _name(ex, head) in AIR:
                    goals[stand] = foot
    reserved = ring.keys() | set(frame.inside)
    for stand, route in dry_bank_routes(ex, start, goals, min_y=min(start[1], y),
                                        max_y=max(start[1], y + 1), max_steps=8, reserved=reserved):
        yield stand, route, Entry(goals[stand], ())


def _surface_cast_cover(ex, ring, missing):
    cover = set()
    for p in dict.fromkeys((*missing, *map(_above, missing))):
        block = ring[p] if p in ring else mining_block(ex, p, force=True)
        if not cast_space(block):
            return None
        if bare(block.get("name")) not in AIR:
            cover.add(p)
    return cover


def _cast_portal_frame_from_lava(ex, state, start, *, ruins_only=False, pool_only=False):
    """Prefer a pool sill; in caves, a backed stone face replaces the temporary mold."""
    underground = _obsidian_underground(ex, state)
    scaffold = cast_scaffold(state)
    wall_item = max((p for p in PLACEABLE_BLOCKS if p in SCAFFOLDS and not p.endswith("_planks")
                     and state.count(p)), key=state.count, default=None) if underground else None
    pool_frames = {}
    expanded_sources = set()
    if not ruins_only:
        pool_levels = range(start[1] - 4, start[1] + 2)
        sources = dict.fromkeys(p for p in lava_anchors(state) if _near(state.st, p, radius=_POOL_RADIUS))
        expanded_sources.update(p for p in sources if not _near(state.st, p, radius=8))
        pool_frames = dict.fromkeys(Frame(base, axis) for base, axis in pool_bases(ex, sources)
                                    if base[1] in pool_levels)
        if not pool_frames:
            lava = scan_blocks(ex, state, "lava", radius=_POOL_RADIUS, limit=32, properties={"level": "0"}, verify=False)
            scanned = dict.fromkeys(tuple(row["pos"]) for row in lava["blocks"])
            origin = _pos(state.st)
            expanded_sources.difference_update(scanned)
            expanded_sources.update(p for p in scanned if dist(origin, block_center(p)) > 8)
            sources.update(scanned)
            pool_frames = dict.fromkeys(Frame(base, axis) for base, axis in pool_bases(ex, sources)
                                        if base[1] in pool_levels)
    if pool_only:
        ruins = ()
        frames = pool_frames
    else:
        observed = scan_blocks(ex, state, OBSIDIAN, radius=12, limit=12)["blocks"]
        ruins = tuple(_frame_candidates(tuple(row["pos"]) for row in observed))
        frames = ruins if ruins_only else (*ruins, *pool_frames, *_new_frames(start))
    for frame in dict.fromkeys(frames):
        kind = "pool" if frame in pool_frames else "ruin" if frame in ruins else "nearby"
        if (site_cooling(state, "cast", frame) or site_cooling(state, kind, frame)
                or (kind == "nearby" and site_cooling(state, "self", frame))):
            continue
        direct = frame.ring[:2] if frame in pool_frames else ()
        if not direct and start[1] not in (frame.base[1], frame.base[1] + 1):
            continue
        ring = {p: mining_block(ex, p, force=True) for p in frame.ring}
        missing = [p for p, block in ring.items() if bare(block.get("name")) != OBSIDIAN and p not in direct]
        cover = ()
        if not underground:
            if ((missing and not scaffold)
                    or any(mining_name(ex, p, force=True) not in AIR for p in frame.inside)
                    or any(not _stable(ex, _ground(p)) for p in frame.ring[:2] if p not in direct)):
                continue
            cover = _surface_cast_cover(ex, ring, missing)
            if cover is None:
                continue
        for home, bank_route, entry in _cast_entries(ex, start, frame, ring, pool=bool(direct)):
            stand = entry.route[-1] if entry.route else home
            front = (stand[0] - entry.foot[0], stand[2] - entry.foot[2])
            if abs(front[0]) + abs(front[1]) != 1:
                continue
            if underground and (not best_pickaxe(state) or not wall_backing(ex, frame, front, direct)):
                continue
            item = wall_item if underground else scaffold
            access = plan_cast_access(ex, state, home, front, missing, wall_stand=stand if underground else None,
                                      item=item, direct=direct) if missing else None
            if missing and access is None:
                continue
            pool_work = plan_pool_bottom(ex, state, home, direct, item) if direct else ()
            if pool_work is None:
                continue
            health = state.st.get("health", 20)
            snap = state.world_scope(), ex._preempt_epoch, state.last_hurt_at, health
            reason = "站位不稳"
            try:
                if expanded_sources.intersection(direct):
                    card_hit("C-1288", "采用原铸门扫描半径之外的已确认门底岩浆源")
                if bank_route:
                    card_hit("C-1243", "沿干燥台阶到落差池岸的铸门站位")
                    yield from _walk(ex, state, bank_route, "overworld", allow_steps=True)
                    if home[1] == start[1] == frame.base[1] + 1:
                        card_hit("C-1288", "沿干岸到与起点同高、比岩浆高一格的门口")
                reason = "挡流没确认"
                if missing or pool_work:
                    yield from cast_frame_cells(ex, state, frame, home, front, item, missing, access,
                                                wall=underground, pool_work=pool_work, cover=cover)
                    if pool_work and (frame.base[1] == start[1] - 4 or len(bank_route) > 6):
                        card_hit("C-1355", "经扩宽的高差或干岸步数直接浇成岩浆池门底")
                if any(mining_name(ex, p, force=True) != OBSIDIAN for p in frame.ring):
                    raise Replan("铸门后未确认十格黑曜石框架")
                reason = "站位不稳"
                yield from _walk(ex, state, entry.route, "overworld")
                if underground:
                    yield from clear_wall_inside(ex, state, frame, stand, front, health)
            except Replan as err:
                if not isinstance(err, EnvBlocked) or err.missing_predicate != "portal_lava_sources":
                    record_site_failure(ex, state, snap, kind, frame, err, casting=True)
                raise portal_failure(reason, err) from err
            clear_cast_failure(state, frame)
            if missing or pool_work:
                card_hit("C-908", "浇铸门框施工完成，交回点火和进门")
            if kind == "ruin" and ruins_only:
                card_hit("C-1249", "优先补齐已有残框，不另开门位")
            return entry.foot, stand
    if ruins_only or pool_only:
        return None
    raise EnvBlocked("没找到平地：未确认干燥净空且可进入的铸门位置", missing_predicate="safe_portal_site",
                     searched_volume="池边源格对、最多 16 处残框及 8 处邻近新门位", wake_on="chunk_moved")


def build_shaped_portal(ex, state, start, *, cast, open_rear=False, sources=None):
    """Prepare a witnessed local face, optionally within eight blocks of a live lava source."""
    if not best_pickaxe(state) or (cast and (
            not state.count("water_bucket")
            or not (state.count("lava_bucket") or state.count("bucket")))):
        return None
    for frame, front, anchors in worksite_candidates(state, start, cast=cast, allow_all_fronts=open_rear):
        if sources is not None and not any(
                max(dist(frame.at(u, 0), p) for u in (1, 2)) <= 8 for p in sources):
            continue
        site = plan_worksite(ex, state, start, frame, front, anchors, cast=cast, open_rear=open_rear)
        if site is None:
            continue
        snap = state.world_scope(), ex._preempt_epoch, state.last_hurt_at, state.hp
        missing = site.missing
        if cast and missing:
            card_hit("C-1314", f"采用自建 4×5 铸门位：永久填补 {len(site.fill)} 格，模具峰值 {site.mold_peak} 块")
        try:
            reason = "站位不稳"
            stand = yield from prepare_worksite(ex, state, site)
            if cast and missing:
                reason = "挡流没确认"
                access, peak = site.cast_access, site.mold_peak
                if open_rear and (site.cut or site.fill):
                    # Replan against the floor and clearance actually prepared.
                    plan = plan_shaped_cast(ex, state, stand, front, missing, frame=frame, cut=frozenset(),
                                            fill=frozenset())
                    if plan is None:
                        raise Replan("整平后未确认模具、施工台阶和干燥退路")
                    access, peak = plan
                if access[2] != front:
                    card_hit("C-1377", "东或南向门位从已核验的负轴侧浇铸，保留原进门方向")
                if open_rear:
                    card_hit("C-1322", "在距岩浆池八格内的自建场地浇铸" if sources is not None
                             else "从干地工位用桶运岩浆浇铸，不在池岸造框")
                yield from cast_frame_cells(ex, state, frame, stand, front, site.mold_item, missing, access,
                                            shaped=True, mold_peak=peak)
            reason = "站位不稳"
            u = min((1, 2), key=lambda col: abs(col - site.first))
            goal = site.apron[u]
            route = _approach(ex, stand, goal)
            if route is None:
                raise Replan("未确认自建门位的进门站位")
            yield from _walk(ex, state, route, "overworld")
            if not cast:
                yield from build_pattern(ex, state, frame, stand=goal)
            if (any(mining_name(ex, p, force=True) != OBSIDIAN for p in frame.ring)
                    or any(mining_name(ex, p, force=True) not in AIR for p in frame.inside)):
                raise Replan("自建门位未确认完整十格和门内净空")
        except Replan as err:
            if cast:
                if not isinstance(err, EnvBlocked) or err.missing_predicate != "portal_lava_sources":
                    record_site_failure(ex, state, snap, "self", frame, err, casting=True)
                raise portal_failure(reason, err) from err
            record_site_failure(ex, state, snap, "self", frame, err)
            raise
        if cast:
            clear_cast_failure(state, frame)
        card_hit("C-1249", "自建门位的十格门框和净空已确认，交回点火")
        return frame.at(u, 1), goal
    if not cast:
        # C-1553: no 4×1 dry prepared site in 32 m; level one and build on it rather
        # than reporting "没找到平地" and dropping the portal.
        built = yield from build_ground_portal(ex, state, start)
        if built is not None:
            return built
    return None


def build_pattern(ex, state, frame, *, stand):
    """Place missing cells of the witnessed 4×5 frame and remove any borrowed corner."""
    order = _placement_order(ex, frame, stand)
    if order is None:
        raise Replan("最小门框的净空、施工距离或有效贴面未确认")
    state.refresh_inventory(ex.client)
    missing = sum(op == "obsidian" for op, _ in order)
    needs_scaffold = any(op == "support" for op, _ in order)
    support = _material_scaffold(state, missing) if needs_scaffold else None
    if state.count(OBSIDIAN) < missing or (needs_scaffold and not support):
        raise Replan("补框前请补实际缺额的普通黑曜石及所需临时整块支撑")
    for op, pos in order:
        status = state.refresh_status(ex.client, max_age_s=0)
        if (_dimension(status) != "overworld" or _cell(_pos(status)) != stand
                or not _standing(ex, status) or not _near(status, pos, radius=4.25)):
            raise Replan("补框时施工站位或维度已变化")
        if op == "remove":
            if _name(ex, pos) != support:
                raise Replan("无法确认自己放置的临时支撑")
            if support not in _HAND_SCAFFOLDS and (pick := best_pickaxe(state)) is not None:
                yield from equip_item(ex, state, pick)
            before = state.count(support)
            try:
                dug = ex.dig(list(pos), collect=True)
            except Replan as exc:
                if failure(exc)[0] == "dig_unconfirmed":
                    state.refresh_status(ex.client, max_age_s=0)
                    state.refresh_inventory(ex.client)
                    raise Replan("临时施工支撑挖掘返回 dig_unconfirmed，方块仍在原处") from exc
                raise
            yield rec("dig", dug, pos=list(pos), purpose="portal_scaffold")
            state.refresh_inventory(ex.client)
            if _name(ex, pos) not in AIR or state.count(support) < before + 1:
                raise Replan("未确认临时施工支撑已拆除并回收")
            continue
        if not _attachment(ex, pos):
            raise Replan("已观察的相邻施工支撑发生变化")
        item = OBSIDIAN if op == "obsidian" else support
        state.refresh_inventory(ex.client)
        before = state.count(item)
        yield from place_block(ex, state, item, pos)
        state.refresh_inventory(ex.client)
        if state.count(item) != before - 1:
            raise Replan("放置后背包未确认恰好少一块施工材料")
    if any(_name(ex, pos) != OBSIDIAN for pos in frame.ring):
        raise Replan("点火前未确认十格有效框架")
    return frame


# Placed under the four base cells when the natural surface is not level enough.
_FOUNDATION_BLOCKS = ("cobblestone", "cobbled_deepslate", "stone", "blackstone",
                      "andesite", "diorite", "granite", "tuff", "dirt")


def _adjacent_frame(start, front, column):
    sx, sy, sz = start
    if front[0]:
        return Frame((sx - front[0], sy, sz - column), "z")
    return Frame((sx - column, sy, sz - front[1]), "x")


def _foundation_order(column, solid):
    """Fill the four base cells outward from the stance column, one support face each."""
    remaining = [u for u in range(4) if u not in solid]
    order = []
    if column in remaining:
        # The cell directly in front of the stance touches the block the bot stands on.
        order.append(column)
        remaining.remove(column)
    supported = {*solid, *order}
    while remaining:
        u = next((u for u in remaining if u - 1 in supported or u + 1 in supported), None)
        if u is None:
            return None
        order.append(u)
        remaining.remove(u)
        supported.add(u)
    return order


def build_ground_portal(ex, state, start):
    """C-1553: level a 4×1 foundation and place the minimum ring when no flat site exists.

    The four base cells are filled outward from the cell directly in front of the
    stance, so every new block has a solid face to click.  The frame itself uses the
    regular ``build_pattern`` (temporary corner supports) and may stand in open air.
    """
    if best_pickaxe(state) is None or state.count(OBSIDIAN) < 10:
        return None
    status = state.refresh_status(ex.client, max_age_s=0)
    if (_dimension(status) != "overworld" or _cell(_pos(status)) != start
            or not _standing(ex, status)):
        return None
    items = [item for item in _FOUNDATION_BLOCKS if state.count(item)]
    if not items:
        return None
    for front in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        for column in (1, 2):
            frame = _adjacent_frame(start, front, column)
            foot = frame.at(column, 0)
            if (foot[0] + front[0], foot[1], foot[2] + front[1]) != start:
                continue
            cells = (*frame.ring, *frame.inside, *(_ground(frame.at(u, 0)) for u in range(4)))
            blocks = mining_blocks(ex, cells, state=state)
            if any(cell not in blocks for cell in cells):
                continue
            if any(bare(blocks[cell].get("name")) not in AIR | {OBSIDIAN} for cell in frame.ring):
                continue
            if any(bare(blocks[cell].get("name")) not in AIR for cell in frame.inside):
                continue
            solid, fill = set(), []
            for u in range(4):
                block = blocks[_ground(frame.at(u, 0))]
                if _stable_block(block):
                    solid.add(u)
                elif is_placement_space(block):
                    fill.append(u)
                else:
                    fill = None
                    break
            if fill is None:
                continue
            order = _foundation_order(column, solid)
            if order is None or set(order) != set(fill):
                continue
            item = next((it for it in items if state.count(it) >= len(order) + 1), None)
            if item is None:
                continue
            if order:
                card_hit("C-1553", f"找不到平地：先用 {item} 垫 4×1 地基 {len(order)} 格再建门")
            for u in order:
                yield from place_block(ex, state, item, _ground(frame.at(u, 0)))
            yield from build_pattern(ex, state, frame, stand=start)
            after = mining_blocks(ex, (*frame.ring, *frame.inside), state=state, force=True)
            if (any(bare(after.get(pos, {}).get("name")) != OBSIDIAN for pos in frame.ring)
                    or any(bare(after.get(pos, {}).get("name")) not in AIR for pos in frame.inside)):
                raise Replan("地表垫基门位未确认十格黑曜石门框和门内净空")
            card_hit("C-1553", "圆石垫平 4×1 地基并放好十格门框，交回点火")
            return frame.at(column, 1), start
    return None


def verify_portal_landing(ex, state):
    """Read the destination in place. Unknown support or return footing suspends movement."""
    status = state.refresh_status(ex.client, max_age_s=0)
    if _dimension(status) != "nether" or status.get("busy") or not _standing(ex, status, through_portal=True):
        raise Replan("已停止移动，等待下界落点的维度、姿态、承重及两格净空确认")
    foot = _cell(_pos(status))
    exits = [side for side in _neighbors(foot) if _standable(ex, side)]
    if not exits:
        raise Replan("下界落脚窄台未见可走向的承重点，留在原地")
    return {
        "dimension": "nether", "pos": list(_pos(status)), "sneaking": status.get("sneaking"),
        "blocking": status.get("blocking"), "exits": [list(pos) for pos in exits],
        "return_portal": next((list(pos) for pos in (foot, *_neighbors(foot))
                               if _name(ex, pos) == PORTAL and _standable(ex, pos, through_portal=True)), None),
    }


def read_first_touch_landing(ex, state):
    """C-1564: read the just-entered nether landing without rejecting hazards.

    The first touch must go straight back, so lava, a hurt tick or a nearby hostile is
    reported to the return flow instead of failing the skill before it can step back
    into the frame.
    """
    status = state.refresh_status(ex.client, max_age_s=0)
    if _dimension(status) != "nether":
        raise Replan("穿门后未确认下界维度，停止移动")
    foot = _cell(_pos(status))
    portal = next((pos for pos in (foot, *_neighbors(foot)) if _name(ex, pos) == PORTAL), None)
    return {
        "dimension": "nether", "pos": list(_pos(status)),
        "return_portal": list(portal) if portal else None,
        "health": status.get("health"), "hazard": _hazard(status),
        "hostile": status.get("nearest_hostile"),
    }


def traverse_portal(ex, state, entry, *, first_touch=False):
    """Approach an active gate, take one entry step, stop before destination reads."""
    yield from _walk(ex, state, entry.route, "overworld")
    status = state.refresh_status(ex.client, max_age_s=0)
    foot = _cell(_pos(status))
    if (_dimension(status) != "overworld" or not _standing(ex, status, through_portal=True)
            or _name(ex, entry.foot) != PORTAL or not _standable(ex, entry.foot, through_portal=True)
            or (foot != entry.foot and (
                abs(foot[0] - entry.foot[0]) + abs(foot[2] - entry.foot[2]) != 1
                or abs(foot[1] - entry.foot[1]) > 1))):
        raise Replan("穿门前未确认活动传送门、相邻承重和净空")
    if foot[1] < entry.foot[1] and _name(ex, _above(_above(foot))) not in AIR:
        raise Replan("进门上踏的头部空间不足")
    stopped = False
    try:
        if foot != entry.foot:
            yield rec("move_to", ex.move_to(pos=_center(entry.foot), rng=0, stop_on=("hurt", "death")),
                      pos=list(entry.foot), purpose="enter_portal")
        for attempt in range(_POLL_LIMIT):
            now = state.refresh_status(ex.client, max_age_s=0)
            if _hazard(now) or now.get("health", 20) < status.get("health", 20):
                # C-1564: a first touch already in the nether must step back into the
                # frame instead of failing the whole skill on the landing hazard.
                if first_touch and _dimension(now) == "nether":
                    break
                raise Replan("穿门时观察到受伤或流体危险，停止移动")
            if _dimension(now) == "nether":
                # §3.1 / §8 1.3.8 ②：切维度后 ready 会先变 false 等下界区块与实体到齐，期间动作报 not_ready。
                if now.get("ready") is True:
                    break
                if attempt + 1 < _POLL_LIMIT:
                    time.sleep(0.15)
                    yield rec("wait_portal", reason="await_nether_ready")
                continue
            if now.get("ready") and (_dimension(now) != "overworld" or _cell(_pos(now)) != entry.foot):
                raise Replan("移动回执未确认站在传送门内，取消继续移动")
            if attempt + 1 < _POLL_LIMIT:
                time.sleep(0.15)
                yield rec("wait_portal", reason="await_dimension")
        else:
            if _dimension(now) == "nether":
                raise Replan("已进入下界但世界加载尚未就绪（ready=false），等待区块和实体到齐后复核落点")
            raise EnvBlocked("站在活动门内仍未确认维度变化",
                             missing_predicate="nether_transition",
                             searched_volume=f"1 次进门，最多 {_POLL_LIMIT} 次状态读取",
                             wake_on="chunk_moved")
        try:
            stop_receipt = ex.client.stop()
        except Exception as exc:
            if failure(exc)[0] == "not_ready":
                raise Replan("下界切维度加载期间动作接口返回 not_ready，请等 ready=true 后复核落点") from exc
            raise Replan(f"穿门后 /stop 失败: {exc}") from exc
        stopped = True
        yield rec("stop", stop_receipt, purpose="portal_landing")
        if isinstance(stop_receipt, dict) and stop_receipt.get("released") is False:
            raise Replan(
                f"穿门后 /stop 等待 {stop_receipt.get('wait_ms')}ms 仍未释放动作锁"
                f"（released=false，action={stop_receipt.get('action')}），暂停后续动作防撞 busy"
            )
        return (read_first_touch_landing(ex, state) if first_touch
                else verify_portal_landing(ex, state))
    finally:
        if not stopped:
            ex.stop()


def _equipped_item_names(state) -> set[str]:
    """Read bare lowercase equipped armor and offhand item names from state."""
    st = state.snapshot() if hasattr(state, "snapshot") else (getattr(state, "st", None) or {})
    inv = getattr(state, "inventory", None) or {}
    names: set[str] = set()
    for src in (st, inv):
        if not isinstance(src, Mapping):
            continue
        armor = src.get("armor")
        entries = armor.values() if isinstance(armor, Mapping) else (armor if isinstance(armor, (list, tuple)) else ())
        for entry in (*entries, src.get("offhand")):
            raw = entry.get("name") if isinstance(entry, Mapping) else (entry if isinstance(entry, str) else None)
            if isinstance(raw, str):
                name = bare(raw.strip().lower())
                if name:
                    names.add(name)
    return names


def nether_blast_block_shortfall(state) -> int:
    return max(0, NETHER_BLAST_BLOCK_MIN - sum(state.count(item) for item in BLAST_BLOCKS))


def nether_optional_gear_missing(state) -> list[str]:
    """Return advisory crossing gear (shield, iron armor); these never block a first trip."""
    equipped = _equipped_item_names(state)
    missing: list[str] = []
    if not (equipped & _PROTECTION_ARMOR or any(state.count(a) >= 1 for a in _PROTECTION_ARMOR)):
        missing.append("iron_armor")
    if state.count("shield") < 1 and "shield" not in equipped:
        missing.append("shield")
    return missing


def nether_preflight_missing(state) -> list[str]:
    """Return missing mandatory Nether expedition pre-flight checklist item codes.

    C-1557: a shield or iron armor needs iron ingots hs0-class bots do not have, so they
    are advisory only. Ignition, four edible portions, and sealing blocks still gate.
    """
    equipped = _equipped_item_names(state)
    food = cooked_food_count(state)
    blast_blocks = sum(state.count(item) for item in BLAST_BLOCKS)
    checks = (
        (NETHER_FOOD_REQUIREMENT, food >= NETHER_FOOD_MIN or food + raw_meat_count(state) >= NETHER_FOOD_MIN),
        (NETHER_BLOCK_REQUIREMENT, blast_blocks >= NETHER_BLAST_BLOCK_MIN),
        ("flint_and_steel", portal_igniter(state) is not None),
    )
    missing = [code for code, ok in checks if not ok]
    if not missing and food < 8:
        card_hit("C-1117", "随身熟食与可食生肉合计满足四份，放行下界行前检查")
    if not missing and (
        food < 24 or blast_blocks < 96
        or not any(item in equipped or state.count(item) for item in ("golden_boots", "golden_helmet"))
        or not memo_for(state).camp_has_recovery_kit(dimension="overworld")
    ):
        card_hit("C-592", "放行旧清单仍会拦下的下界行前装备")
    return missing


def nether_preflight_ready(state) -> bool:
    """Return whether the mandatory Nether expedition supplies are ready."""
    return not nether_preflight_missing(state)


def nether_entry_achieved(state) -> bool:
    """Return whether the server already recorded story/enter_the_nether for this life."""
    completed = getattr(state, "completed_advancements", None) or ()
    return any(
        isinstance(aid, str) and bare(aid).strip().lower() == _ENTER_NETHER_ADVANCEMENT
        for aid in completed
    )


def first_touch_entry_ready(state) -> bool:
    """C-1564: the first crossing needs only ignition, a fed bar and ten HP.

    The advancement fires on the dimension change, so a first touch must not wait for
    the expedition food/blocks/shield/armor checklist. Once story/enter_the_nether is
    recorded, the ordinary pre-flight list applies again.
    """
    if nether_entry_achieved(state):
        return False
    st = state.snapshot()
    food, health = st.get("food"), st.get("health")
    ignition = portal_igniter(state) is not None or memo_for(state).has_active_portal(dimension="overworld")
    return (
        ignition
        and type(food) in (int, float) and not isinstance(food, bool) and food >= _FIRST_TOUCH_MIN_FOOD
        and type(health) in (int, float) and not isinstance(health, bool) and health >= _FIRST_TOUCH_MIN_HP
    )


def _first_touch_danger(status, baseline_hp) -> bool:
    if _hazard(status):
        return True
    health = status.get("health")
    if (type(health) in (int, float) and not isinstance(health, bool)
            and type(baseline_hp) in (int, float) and not isinstance(baseline_hp, bool)
            and health < baseline_hp - 0.01):
        return True
    hostile = status.get("nearest_hostile")
    dist = hostile.get("dist") if isinstance(hostile, Mapping) else None
    return (type(dist) in (int, float) and not isinstance(dist, bool)
            and 0 <= dist <= _FIRST_TOUCH_HOSTILE_RADIUS)


def _first_touch_baseline(landing, before_hp):
    if type(before_hp) in (int, float) and not isinstance(before_hp, bool):
        return before_hp
    health = landing.get("health")
    return health if type(health) in (int, float) and not isinstance(health, bool) else None


def return_from_first_touch(ex, state, landing, *, before_hp=None):
    """C-1564: first touch goes straight back through the gate it came from.

    No landing bunker and no exploration: stay inside the nether-side frame (or walk
    back into it), wait for the dimension to flip to the overworld, then remember the
    gate coordinates. Lava, a hurt tick or a hostile within three blocks re-enters the
    frame immediately.
    """
    card_hit("C-1564", "已到下界，原路回主世界")
    memo = memo_for(state)
    portal = landing.get("return_portal")
    portal_cell = tuple(portal) if portal else None
    baseline = _first_touch_baseline(landing, before_hp)
    status = state.refresh_status(ex.client, max_age_s=0)
    if _dimension(status) == "overworld":
        memo.record_active_portal(_pos(status), dimension="overworld")
        yield rec("portal_return", {"dimension": "overworld", "pos": list(_pos(status))})
        return status

    def inside(now) -> bool:
        return _cell(_pos(now)) == portal_cell or _name(ex, _cell(_pos(now))) == PORTAL

    if portal_cell is not None and not inside(status):
        if _first_touch_danger(status, baseline) or landing.get("hazard"):
            card_hit("C-1564", "下界落地危险，立刻回到下界侧门框内")
        yield rec("move_to", ex.move_to(pos=_center(portal_cell), rng=0, stop_on=("hurt", "death")),
                  pos=list(portal_cell), purpose="return_portal")
    for attempt in range(_FIRST_TOUCH_RETURN_POLLS):
        status = state.refresh_status(ex.client, max_age_s=0)
        if _dimension(status) == "overworld":
            memo.record_active_portal(_pos(status), dimension="overworld")
            yield rec("portal_return", {"dimension": "overworld", "pos": list(_pos(status))})
            return status
        if (portal_cell is not None and not inside(status)
                and (_first_touch_danger(status, baseline) or landing.get("hazard"))):
            card_hit("C-1564", "下界落地持续危险，立刻回到下界侧门框内")
            yield rec("move_to", ex.move_to(pos=_center(portal_cell), rng=0, stop_on=("hurt", "death")),
                      pos=list(portal_cell), purpose="return_portal")
        if attempt + 1 < _FIRST_TOUCH_RETURN_POLLS:
            time.sleep(_FIRST_TOUCH_RETURN_SLEEP_S)
            yield rec("wait_portal", reason="await_overworld_return")
    raise EnvBlocked(
        "首次摸门已到下界，但站在门框内等待仍未传送回主世界",
        missing_predicate="nether_return_portal",
        searched_volume=f"下界落点及门框，最多 {_FIRST_TOUCH_RETURN_POLLS} 次状态读取",
        wake_on="chunk_moved",
    )
