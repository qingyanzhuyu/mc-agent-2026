"""Single-spider defense and covered mine-mouth combat; never chase an entity."""
from __future__ import annotations

from dataclasses import dataclass
from math import dist
from time import monotonic, sleep
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError, FATAL, RequestDeadlineExceeded, request_deadline
from ..runtime import Replan
from .base import failure, rec
from .camp_plan import is_protected_cell
from .combat_control import check_interrupted, check_preempted
from .combat_materials import carried_sword
from .combat_scene import _aim, gate_reason
from .day_hunt import SPIDER_RADIUS, STOP_ON, can_swing_spider, living, spider_candidate
from .encounter import _retreat_clear, wait_attack_cooldown
from .field import _drop_name, _standable_cell, collect_drops, equip_item, scan_entities
from .items import AIR, PLACEABLE_BLOCKS, SOLID_SUPPORT, bare, best_axe, best_pickaxe, pick_placeable
from .observations import observe_block, refresh_inventory
from .sightline import block_cell, can_reach_block, feet_pos
from .surface_return import is_underground
from .tunnel_seal import TunnelSeal
from .voxel_cache import get_block_snapshot, track_local_mutation, voxel_cache_for

ACTIVE_STOCK = 3
PASSIVE_STOCK = 7
_AIR = AIR - {"void_air"}
_WALL = SOLID_SUPPORT | frozenset(PLACEABLE_BLOCKS) | {"bedrock"}
_TYPES = ("hostile", "spider", "cave_spider", "creeper", "skeleton", "stray", "bogged", "parched")
_RETRY = WeakKeyDictionary()


def mine_weapon(state, *, close=False):
    return carried_sword(state) or (None if close else best_axe(state)) or best_pickaxe(state)


def underground_spider_context(state, st, client=None):
    if bare(st.get("dimension")) != "overworld" or not st.get("pos"):
        return False
    if is_underground(state):
        return True
    x, y, z = block_cell(st["pos"])
    # Depth only nominates an opportunity. Execution and safety dispatch require a solid roof.
    return y < 40 and (client is None or _wall(get_block_snapshot(client, (x, y + 2, z), force=True)))


def lone_mine_spider(state, st, rows, *, origin=None):
    if len(rows) >= 40:
        return None
    live = [row for row in rows if living(row) and (
        row.get("type") == "hostile" or bare(row.get("name")) in _TYPES
    )]
    if len(live) != 1 or not spider_candidate(spider := live[0], origin or feet_pos(st)):
        return None
    if (enemy := st.get("nearest_hostile")) and enemy.get("id") != spider["id"]:
        return None
    if (retry := _RETRY.get(state)) and retry[:2] == (state.world_scope(), spider["id"]) and retry[2] > monotonic():
        return None
    return spider


def _enemies(client, *, radius=SPIDER_RADIUS):
    scan = client.get_entities(radius=radius, types=list(_TYPES))
    rows = scan.get("entities")
    if scan.get("ready") is False or not isinstance(rows, list) or len(rows) >= 40:
        raise Replan("无法确认矿道蜘蛛周边敌情")
    return rows


def close_spider_hint(st):
    enemy = st.get("nearest_hostile") or {}
    distance = enemy.get("dist")
    return bare(enemy.get("name")) == "spider" and type(distance) in (int, float) and distance <= 3


def close_spider_candidate(client, state, st):
    if (client is None or not close_spider_hint(st) or state.count("string") >= PASSIVE_STOCK
            or not mine_weapon(state, close=True) or gate_reason(state, st, min_health=12)
            or state.get_in_wall() is not None or state.has_contact_fire(st)):
        return None
    try:
        if not underground_spider_context(state, st, client):
            return None
        spider = lone_mine_spider(state, st, _enemies(client))
    except Replan:
        return None
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return None
    if spider is not None and dist(feet_pos(st), spider["pos"]) <= 3:
        return spider
    return None


def _air(block):
    return bare(block.get("name")) in _AIR


def _wall(block):
    return bare(block.get("name")) in _WALL and (block.get("properties") or {}).get("waterlogged") not in (True, "true")


def _center(cell):
    x, y, z = cell
    return x + 0.5, y, z + 0.5


@dataclass(frozen=True)
class Mouth:
    gate: tuple[int, int, int]
    firing: tuple[int, int, int]
    retreat: tuple[int, int, int]
    direction: tuple[int, int]

    def ahead(self, target):
        x, y, z = self.gate
        dx, dz = self.direction
        tx, ty, tz = target["pos"]
        return abs(ty - y) <= 1 and (tx - x - 0.5) * dx + (tz - z - 0.5) * dz >= 0.5

    def faces(self, st):
        x, _, z = _center(self.gate)
        dx, dz = self.direction
        return x + dx, st["pos"][1] + 0.8, z + dz


def mine_mouth(ex, state, st, spider):
    x, y, z = gate = block_cell(st["pos"])
    tx, _, tz = spider["pos"]
    ax, az = tx - x - 0.5, tz - z - 0.5
    dx, dz = ((1 if ax > 0 else -1, 0) if abs(ax) >= abs(az) else (0, 1 if az > 0 else -1))
    firing = x - dx, y, z - dz
    retreat = x - 2 * dx, y, z - 2 * dz
    plan = Mouth(gate, firing, retreat, (dx, dz))
    if not plan.ahead(spider):
        return None
    solid, air = [], []
    for a, b, c in (gate, firing, retreat):
        solid.extend(((a, b - 1, c), (a, b + 2, c)))
        for level in (b, b + 1):
            air.append((a, level, c))
            solid.extend(((a - dz, level, c + dx), (a + dz, level, c - dx)))
    a, c = x + dx, z + dz
    air.extend(((a, y, c), (a, y + 1, c)))
    flanks = tuple(((a + s * dz, y, c - s * dx), (a + s * dz, y + 1, c - s * dx)) for s in (-1, 1))
    blocks = voxel_cache_for(state).get_blocks_batch(
        ex.client, (*solid, *air, *flanks[0], *flanks[1]), dimension="overworld", force=True,
    )
    if (all(_wall(blocks.get(cell, {})) for cell in solid) and all(_air(blocks.get(cell, {})) for cell in air)
            and any(all(_air(blocks.get(cell, {})) for cell in flank) for flank in flanks)):
        return plan
    return None


def _guard(ex, state, scope, epoch):
    if state.world_scope() != scope or state.get_in_wall() is not None or state.has_contact_fire():
        raise Replan("矿道蜘蛛作业期间世界或险情已变化")
    check_preempted(ex, state, epoch)


def _move(ex, state, pos):
    result = ex.move_to(pos=list(pos), rng=0, timeout=3, retries=0, stop_on=STOP_ON)
    yield rec("move_to", result, pos=pos)
    check_interrupted(result)
    st = state.refresh_status(ex.client, max_age_s=0)
    if dist(feet_pos(st), pos) > 0.35 or gate_reason(state, st, min_health=0):
        raise Replan("未确认到达矿道防守落点")
    return st


def _retreat_and_seal(ex, state, st, mouth, target_id, scope, epoch):
    if not _retreat_clear(ex, st["pos"], _center(mouth.retreat), max_distance=2):
        raise Replan("未确认矿道后退落脚点")
    st = yield from _move(ex, state, _center(mouth.retreat))
    x, y, z = mouth.firing
    seal = TunnelSeal(mouth.firing, mouth.retreat, target_id, (scope, state.connection_epoch),
                      state.last_hurt_at, state.last_hurt_seq, st["health"])
    for cell in ((x, y, z), (x, y + 1, z)):
        _guard(ex, state, scope, epoch)
        if (not any(state.count(b) for b in PLACEABLE_BLOCKS) or is_protected_cell(cell)
                or not _air(observe_block(ex, cell, force=True)) or not can_reach_block(ex, st, cell)):
            break
        block = pick_placeable(state)
        with track_local_mutation(ex, state, cell, kind="place", dimension="overworld"):
            result = ex.place(block, pos=list(cell), stop_on=STOP_ON, retries=0)
        yield rec("place", result, pos=cell, item=block)
        check_interrupted(result)
        if bare(observe_block(ex, cell, force=True).get("name")) != block:
            break
    else:
        state.tunnel_seal = seal
        card_hit("C-999", "矿道口猎蛛低血后退并核实两格封口")


_DROPS = ("string", "spider_eye")


def _pickup(ex, state, target_id, scope, epoch, min_hp, *, observed=None):
    def safe():
        st = state.refresh_status(ex.client, max_age_s=0)
        _guard(ex, state, scope, epoch)
        if gate_reason(state, st, min_health=min_hp) or any(
            row.get("id") != target_id and living(row) for row in _enemies(ex.client)
        ) or ((enemy := st.get("nearest_hostile")) and enemy.get("id") != target_id):
            raise Replan("击杀后敌情或站位变化，停止捡拾")
        return st

    if observed is None:
        scan = scan_entities(ex, state, "item", radius=4)
        if not scan["ready"]:
            return
        observed = scan["entities"]
    st = safe()
    for item in _DROPS:
        rows = [row for row in observed if _drop_name(row) == item and (
            (_standable_cell(ex, row["pos"]) and block_cell(row["pos"]) == block_cell(st["pos"]))
            or _retreat_clear(ex, st["pos"], row["pos"], max_distance=4)
        )]
        if rows:
            st = safe()
            yield from collect_drops(ex, state, item, radius=4, max_targets=1, observed=rows)
            st = safe()


def fight_mine_spider(ex, state, st, spider, weapon, *, mouth=None, resume=False):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    target_id = spider["id"]
    home = feet_pos(st)
    held = (state.inventory or {}).get("held") or {}
    held = bare(held.get("name")) if isinstance(held, dict) else bare(held)
    end = monotonic() + 30
    last_hit = float("-inf")
    interval = 0.625 if weapon.endswith("_sword") else 0.833 if weapon.endswith("_pickaxe") else 1.25
    min_hp = 10 if mouth else 12
    attacked = killed = False
    last_contact = None
    observed_drops = None
    try:
        _guard(ex, state, scope, epoch)
        if mouth:
            if not _retreat_clear(ex, home, _center(mouth.firing), max_distance=2):
                raise Replan("未确认矿道口退一格的站位")
            st = yield from _move(ex, state, _center(mouth.firing))
            _guard(ex, state, scope, epoch)
            ex.look(pos=mouth.faces(st))  # §4.17, does not acquire the action lock.
        firing = block_cell(st["pos"])
        while monotonic() < end:
            wait_attack_cooldown(last_hit, interval)
            with request_deadline(end, monotonic):
                st = state.refresh_status(ex.client, max_age_s=0)
                _guard(ex, state, scope, epoch)
                enemies = _enemies(ex.client, radius=SPIDER_RADIUS + 2 if mouth else SPIDER_RADIUS)
                spider = lone_mine_spider(state, st, enemies, origin=home)
            if spider is None or spider["id"] != target_id:
                # A one-hit receipt can precede the server's death update (§4.6).
                if last_contact and not any(living(row) for row in enemies):
                    if any(row.get("id") == target_id for row in enemies):
                        evidence = "observed_dead"
                    else:
                        scan = scan_entities(ex, state, "item", radius=4)
                        observed_drops = [row for row in scan["entities"] if _drop_name(row) in _DROPS
                                          and dist(row["pos"], last_contact) <= 2] if scan["ready"] else []
                        evidence = "target_gone_near_drops" if observed_drops else None
                    if evidence:
                        killed = True
                        yield rec("spider_kill", {"evidence": evidence}, entity=target_id)
                        break
                raise Replan("蜘蛛不再落单，交还安全调度")
            if (st.get("health", 0) < min_hp or gate_reason(state, st, min_health=min_hp)
                    or block_cell(st["pos"]) != firing or not _standable_cell(ex, st["pos"])):
                if (mouth and st.get("health", 0) < min_hp and not gate_reason(state, st, min_health=0)
                        and block_cell(st["pos"]) == firing):
                    yield from _retreat_and_seal(ex, state, st, mouth, target_id, scope, epoch)
                raise Replan("矿道猎蛛血量或站位不再安全，停止接战")
            if mouth and not mouth.ahead(spider):
                raise Replan("蜘蛛不在矿道口外，停止接战")
            if not can_swing_spider(ex, st, _aim(spider)):
                if not mouth:
                    return False
                sleep(min(0.25, max(0.0, end - monotonic())))
                continue
            _guard(ex, state, scope, epoch)
            if (remaining := end - monotonic()) < 0.05:
                break
            if not attacked:
                card_hit("C-999", "矿道口隔口击杀蜘蛛" if mouth else "挖矿途中顺手打死单只蜘蛛")
                attacked = True
            try:
                with request_deadline(end, monotonic):
                    result = ex.attack(target_id, timeout_ms=min(750, int(remaining * 1000)), max_hits=1,
                                       chase=False, weapon=weapon, stop_on=STOP_ON)
            except Replan as exc:
                code, details = failure(exc)
                if code == "interrupted" and details.get("cause", details.get("interrupted_by")) == "hurt":
                    result = {"interrupted_by": "hurt"}
                elif mouth and code in ("out_of_reach", "blocked_by_wall"):
                    result = {"code": code}
                else:
                    raise
            if result.get("hits", 0) > 0:
                last_contact = spider["pos"]
            last_hit = monotonic()
            killed = result.get("killed") is True
            yield rec("spider_kill" if killed else "attack", result, entity=target_id)
            if result.get("interrupted_by") != "hurt":
                check_interrupted(result)
            if killed:
                break
        if not killed:
            raise Replan("矿道口等候或挥击已达 30 秒，停止接战")
        _guard(ex, state, scope, epoch)
        yield from _pickup(ex, state, target_id, scope, epoch, min_hp, observed=observed_drops)
        refresh_inventory(ex, state)
        if resume:
            st = state.refresh_status(ex.client, max_age_s=0)
            if dist(feet_pos(st), home) > 0.35:
                if not _retreat_clear(ex, st["pos"], home, max_distance=4):
                    raise Replan("蜘蛛掉落已拾取，但不能确认原采矿站位")
                yield from _move(ex, state, home)
            _guard(ex, state, scope, epoch)
            if held and held != weapon and state.count(held):
                yield from equip_item(ex, state, held)
        return True
    except RequestDeadlineExceeded as exc:
        raise Replan("矿道口等候或挥击已达 30 秒，停止接战") from exc
    finally:
        if not killed:
            _RETRY[state] = (scope, target_id, monotonic() + 30)


def defend_during_mining(ex, state, st):
    if not close_spider_hint(st):
        return st
    if spider := close_spider_candidate(ex.client, state, st):
        yield from fight_mine_spider(ex, state, st, spider, mine_weapon(state, close=True), resume=True)
        return state.refresh_status(ex.client, max_age_s=0)
    return st
