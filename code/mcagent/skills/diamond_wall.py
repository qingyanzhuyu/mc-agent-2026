"""Approach through an enclosed 1×2 gallery, not through the cave being surveyed."""
from __future__ import annotations

from collections.abc import Mapping
from itertools import chain
import math
from time import monotonic, sleep

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .diamond_site import CARDINALS, DIAMOND_ORES, _safe_status, _settled_status
from .items import AIR, bare
from .mining import SOLID_SUPPORT, matches_fluid
from .mining_terrain import mining_block, mining_blocks
from .observations import refresh_inventory
from .ore_ledger import OVERWORLD_ALL_ORES
from .recipes import craft_recipe
from .sightline import can_reach_block, block_cell, feet_pos, foot_center

_STOP = ("hurt", "death")
_WALL = SOLID_SUPPORT | DIAMOND_ORES | set(OVERWORLD_ALL_ORES) | {"bedrock", "obsidian", "occluded"}
_CUT = SOLID_SUPPORT - set(OVERWORLD_ALL_ORES)
_SCULK = ("sculk_sensor", "calibrated_sculk_sensor", "sculk_shrieker", "sculk_catalyst")
_WATCH = 16
_GALLERY_AIR = frozenset({"air", "torch", "wall_torch"})


def offset(cell, dx=0, dy=0, dz=0):
    return cell[0] + dx, cell[1] + dy, cell[2] + dz


def faces(cell):
    yield offset(cell, dy=-1)
    yield offset(cell, dy=1)
    for dx, dz in CARDINALS:
        yield offset(cell, dx, dz=dz)


def _body(tread):
    return tread, offset(tread, dy=1)


def _obstacle(block):
    return bare(block.get("name")) in _WALL and not matches_fluid(block)


def cave_face(ex, ore, known_air):
    """True for a hazard or a face outside the verified tunnel; None is unknown."""
    neighbors = tuple(c for c in faces(ore) if c not in known_air)
    blocks = mining_blocks(ex, neighbors)
    unknown = False
    for cell in neighbors:
        block = blocks.get(cell) or {}
        if matches_fluid(block) or bare(block.get("name")) in AIR:
            return True
        unknown |= not bool(block.get("name"))
    return None if unknown else False


def _route(start, end, axes):
    cur = list(start)
    path = []
    for axis in axes:
        while cur[axis] != end[axis]:
            cur[axis] += 1 if cur[axis] < end[axis] else -1
            path.append(tuple(cur))
    return tuple(path)


def wall_plan(status, ore):
    """Same-height cardinal routes to a side face, ending one cell short of the ore."""
    origin = block_cell(status["pos"])
    if ore[1] not in (origin[1], origin[1] + 1):
        return ()
    routes = {}
    for dx, dz in CARDINALS:
        stand = (ore[0] + dx, origin[1], ore[2] + dz)
        for axes in ((0, 2), (2, 0)):
            route = _route(origin, stand, axes)
            if all(ore not in _body(tread) for tread in route):
                routes[route] = None
    return tuple(sorted(routes, key=len))


def _enclosed(ex, tread, known_air, *, cut=()):
    body = _body(tread)
    floor = offset(tread, dy=-1)
    shell = set(chain.from_iterable(map(faces, body))).difference(body)
    cells = (*body, *shell)
    blocks = mining_blocks(ex, cells, max_age_s=0.35)
    if not _obstacle(blocks.get(floor) or {}):
        return False
    for cell in shell - {floor}:
        block = blocks.get(cell) or {}
        if not _obstacle(block) and not (cell in known_air and bare(block.get("name")) in _GALLERY_AIR):
            return False
    for cell in body:
        block = blocks.get(cell) or {}
        if matches_fluid(block):
            return False
        name = bare(block.get("name"))
        if name not in _GALLERY_AIR and not (cell in cut and name in _CUT):
            return False
        if name in _GALLERY_AIR and cell not in known_air:
            return False
    return True


def _gear(state, status):
    armor = state.inventory.get("armor") or {}
    hp = status.get("health")
    return (type(hp) in (int, float) and hp >= 14 and state.count("shield") > 0
            and state.count("cobblestone") >= 16 and any(
                isinstance(item, Mapping) and bare(item.get("name")).startswith("iron_")
                for item in armor.values()
            ))


def _offhand_shield(state):
    item = state.inventory.get("offhand") or {}
    return bare(item.get("name")) == "shield"


def _hostiles(ex, st, ore):
    radius = math.ceil(math.dist(feet_pos(st), ore) + _WATCH)
    mobs = ex.client.get_entities(radius=radius, types=["hostile"]).get("entities")
    if not isinstance(mobs, list) or len(mobs) >= 40:
        return True
    nearby = []
    for row in mobs:
        if not row.get("pos"):
            return True
        if math.dist(ore, row["pos"]) <= _WATCH:
            nearby.append(bare(row.get("name")))
    return len(nearby) >= 3 or any(n in {"skeleton", "stray", "bogged", "wither_skeleton", "creeper"} for n in nearby)


def _hazard(ex, st, ore):
    # The observation API is bot-centred (§3.3/3.5), not target-centred.
    radius = math.ceil(math.dist(feet_pos(st), ore) + _WATCH)
    result = ex.client.find_blocks(types=list(_SCULK), radius=radius, limit=256)
    special = result.get("blocks")
    if not isinstance(special, list) or result.get("total", len(special)) > len(special):
        return True
    for hit in special:
        name, pos = bare(hit.get("name")), hit.get("pos")
        if not pos:
            return True
        if name in _SCULK and math.dist(ore, pos) <= _WATCH:
            return True
    # Reject even a small lava shelf. A bot-centred radius of 12 covers the opening's probe.
    result = ex.client.find_blocks(types=["lava"], radius=12, limit=256)
    lava = result.get("blocks")
    if not isinstance(lava, list) or result.get("total", len(lava)) > len(lava):
        return True
    return any(not (pos := hit.get("pos")) or (
        0 <= ore[1] - pos[1] <= 8 and math.hypot(ore[0] - pos[0], ore[2] - pos[2]) <= 6
    ) for hit in lava) or _hostiles(ex, st, ore)


def mine_wall_ore(ex, state, ore, routes, *, known_air, protected, pick, guard):
    """Return whether the ore was removed, always closing before walking away."""
    start = _safe_status(ex, state, "overworld", force=True)
    refresh_inventory(ex, state)
    if not _gear(state, start):
        card_hit("C-1259", "洞壁钻矿入账，血量、铁甲、盾或圆石不足不开口")
        return False
    origin = block_cell(start["pos"])
    air = known_air
    air.update(_body(origin))
    if not _enclosed(ex, origin, air):
        return False
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hurt = state.last_hurt_at
    trail = [origin]

    def stance(tread):
        if (state.safety_intent or {}).get("severity") == "urgent":
            raise Replan("洞壁矿道被安全抢占")
        st = _settled_status(ex, state, "overworld")
        if (block_cell(st["pos"]) != tread or state.world_scope() != scope or ex._preempt_epoch != epoch
                or state.last_hurt_at > hurt):
            raise Replan("洞壁矿道站位改变、受伤或被安全抢占")
        return st

    def walk(dest):
        stance(trail[-1])
        if not _enclosed(ex, dest, air):
            raise Replan("洞壁矿道未确认原路踏格")
        pos = foot_center(dest)
        receipt = ex.move_to(pos=pos, rng=0, retries=0, timeout=5.0, stop_on=_STOP)
        yield rec("move_to", receipt, pos=pos, reason="diamond_wall_gallery")
        stance(dest)
        if receipt.get("interrupted_by") or receipt.get("partial"):
            raise Replan("洞壁矿道移动未确认")

    def retreat():
        while len(trail) > 1:
            yield from walk(trail[-2])
            trail.pop()

    def seal():
        st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or st.get("alive") is False
                or not st.get("pos") or block_cell(st["pos"]) != trail[-1]):
            raise Replan("洞壁封口不能跨站位或安全抢占")
        name = bare(mining_block(ex, ore, force=True).get("name"))
        if name in DIAMOND_ORES:
            return None  # The dig did not open the wall.
        if name != "cobblestone":
            if not can_reach_block(ex, st, ore, reject_waterlogged=True):
                raise Replan("洞壁封口失去相邻视线")
            receipt = ex.place("cobblestone", list(ore), stop_on=("death",), retries=1)
            if bare(mining_block(ex, ore, force=True).get("name")) != "cobblestone":
                raise Replan("洞壁取矿后未确认封口")
            card_hit("C-1259", "留在 1×2 干巷内用圆石封回矿格")
            return receipt
        return None

    for route in routes:
        # Don't open a side wall into an adjacent void, even to make the return path shorter.
        for tread in route:
            if guard() is False:
                yield from retreat()
                return False
            st = stance(trail[-1])
            cuts = tuple(reversed(_body(tread)))
            if ore in cuts or not _enclosed(ex, tread, air, cut=cuts):
                break
            for cell in cuts:
                if guard() is False:
                    yield from retreat()
                    return False
                st = stance(trail[-1])
                if not _enclosed(ex, tread, air, cut=cuts):
                    break
                if cell in air:
                    continue
                if cell in protected or not can_reach_block(ex, st, cell, reject_waterlogged=True):
                    break
                receipt = ex.dig(list(cell), collect=False, tool=pick, stop_on=_STOP, retries=0)
                yield rec("dig", receipt, pos=list(cell), reason="diamond_wall_gallery")
                if receipt.get("interrupted_by") or bare(mining_block(ex, cell, force=True).get("name")) not in AIR:
                    raise Replan("洞壁矿道开凿未确认")
                air.add(cell)
            else:
                yield from walk(tread)
                trail.append(tread)
                continue
            break
        else:
            tread = trail[-1]
            if guard() is False:
                yield from retreat()
                return False
            if ore in protected or cave_face(ex, ore, air) is not True:
                yield from retreat()
                continue
            st = stance(tread)
            if _hazard(ex, st, ore):
                card_hit("C-1259", "洞壁目标十六格内近敌、幽匿或近处岩浆，换目标")
                yield from retreat()
                return False
            if not _offhand_shield(state):
                yield rec("equip", ex.equip("shield", slot="offhand"), item="shield")
            lamp = next((p for p in faces(tread) if p[1] == tread[1] and p in air
                         and _obstacle(mining_block(ex, offset(p, dy=-1)))
                         and can_reach_block(ex, st, p)), None)
            if lamp is None:
                yield from retreat()
                return False
            # §3.4 has no guaranteed light field; light the tunnel side before opening.
            if bare(mining_block(ex, lamp).get("name")) not in {"torch", "wall_torch"}:
                if not state.count("torch"):
                    if not state.count("stick") or not (state.count("coal") or state.count("charcoal")):
                        yield from retreat()
                        return False
                    yield from craft_recipe(ex, state, "torch", 1)
                yield rec("place", ex.place("torch", list(lamp), stop_on=_STOP, retries=0),
                          pos=list(lamp), reason="diamond_wall_light")
            st = stance(tread)
            refresh_inventory(ex, state)
            outside = tuple(c for c in faces(ore) if c not in air)
            samples = mining_blocks(ex, outside, force=True)
            dry = (all(samples.get(c, {}).get("name") and not matches_fluid(samples[c]) for c in outside)
                   and _obstacle(samples.get(offset(ore, dy=-1), {})))
            if (guard() is False or not dry or not _gear(state, st) or not _offhand_shield(state)
                    or _hazard(ex, st, ore)
                    or not _enclosed(ex, tread, air) or not can_reach_block(ex, st, ore, reject_waterlogged=True)
                    or bare(mining_block(ex, ore, force=True).get("name")) not in DIAMOND_ORES):
                yield from retreat()
                return False
            before = state.count("diamond")
            attempted_seal = False
            try:
                card_hit("C-1259", "安全复核后从封闭短巷只挖最后一格钻矿")
                try:
                    receipt = ex.dig(list(ore), collect=False, tool=pick, stop_on=_STOP, retries=0)
                except (ApiError, Replan) as exc:
                    code, detail = failure(exc)
                    yield rec("dig", pos=list(ore), error_code=code, error=detail)
                    raise
                pickup_until = monotonic() + 0.65
                yield rec("dig", receipt, pos=list(ore), reason="diamond_wall_opening")
                # Never use gateway pickup pathing at an opening. Wait only for passive pickup.
                if not receipt.get("interrupted_by") and not _hostiles(ex, st, ore):
                    while True:
                        refresh_inventory(ex, state)
                        if state.count("diamond") > before or state.last_hurt_at > hurt:
                            break
                        wait = pickup_until - monotonic()
                        if wait <= 0:
                            break
                        sleep(min(0.1, wait))
                attempted_seal = True
                closure = seal()
                if closure is not None:
                    yield rec("place", closure, pos=list(ore), reason="diamond_wall_seal")
            finally:
                # Generator aborts between dig and place still have the same single-flight guard.
                if not attempted_seal and state.world_scope() == scope and ex._preempt_epoch == epoch:
                    seal()
            yield from retreat()
            return bare(receipt.get("dug")) in DIAMOND_ORES
        yield from retreat()
    return False
