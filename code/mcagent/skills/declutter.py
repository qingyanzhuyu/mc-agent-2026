"""Relieve inventory pressure in place without spending useful or reserved stock."""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from itertools import chain
from math import cos, dist, inf, isfinite, pi, remainder, sin, tau
from time import monotonic, sleep
from typing import NamedTuple, TYPE_CHECKING
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import Skill, rec
from .block_table import BLOCK_TABLE
from .camp_plan import SWORD_ORDER, empty_slot_count
from .items import AIR, AXE_ORDER, PICKAXE_ORDER, SOLID_SUPPORT, bare, stack_remaining_durability
from .observations import observe_block, refresh_inventory
from .registry import register
from .sightline import Cell, Point3, block_cell, feet_pos
from .terrain_scan import OCCLUDED, section_names
from .voxel_cache import get_cached_blocks

if TYPE_CHECKING:
    from ..loop.reserve import ReservationBook
    from ..runtime import Executor, State

_DROP_ALL = frozenset({
    "oak_leaves", "spruce_leaves", "birch_leaves", "jungle_leaves", "acacia_leaves",
    "dark_oak_leaves", "mangrove_leaves", "cherry_leaves", "pale_oak_leaves",
    "azalea_leaves", "flowering_azalea_leaves", "leaf_litter", "dead_bush", "short_grass",
    "tall_grass", "fern", "large_fern", "vine", "diorite", "granite", "andesite", "tuff",
    "calcite", "dripstone_block",
})
_KEEP_FOUR = frozenset({
    "oak_sapling", "spruce_sapling", "birch_sapling", "jungle_sapling", "acacia_sapling",
    "dark_oak_sapling", "cherry_sapling", "pale_oak_sapling", "mangrove_propagule",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet", "red_tulip",
    "orange_tulip", "white_tulip", "pink_tulip", "oxeye_daisy", "cornflower",
    "lily_of_the_valley", "wither_rose", "torchflower", "sunflower", "lilac", "rose_bush",
    "peony", "pitcher_plant", "pink_petals", "wildflowers", "open_eyeblossom", "closed_eyeblossom",
    "spore_blossom",
})
_MINING_BYPRODUCT_KEEP = {"raw_copper": 64, "gravel": 32, "flint": 16}
_KEEP = {**dict.fromkeys(_DROP_ALL, 0), **dict.fromkeys(_KEEP_FOUR, 4),
         "dirt": 32, "sand": 64, "rotten_flesh": 8, **_MINING_BYPRODUCT_KEEP}
_EMERGENCY_MINING_KEEP = {
    "raw_copper": 0, "raw_gold": 0, "smooth_basalt": 0, "stone_bricks": 0, "stone_brick_slab": 0,
    "lapis_lazuli": 64, "redstone": 64,
}
_AGGRESSIVE_KEEP = {**_KEEP, **dict.fromkeys(_KEEP_FOUR, 0), **_EMERGENCY_MINING_KEEP,
                    "dirt": 16, "rotten_flesh": 0, "sand": 16, "gravel": 8, "flint": 4}
_POST_IRON_RAW_COPPER_KEEP = 16
_BRIDGE_STONE = ("cobblestone", "cobbled_deepslate")
BULK_BUILDING = frozenset((*_BRIDGE_STONE, "dirt"))
SHAFT_SEAL_CARRY = {"cobblestone": 12, "cobbled_deepslate": 8, "dirt": 16}
_BRIDGE_OFFCUT = 16
_EMERGENCY_TOOL_ORDERS = (PICKAXE_ORDER, AXE_ORDER, SWORD_ORDER)
_LOW_TIER_TOOLS = frozenset(name for order in _EMERGENCY_TOOL_ORDERS for name in order
                            if name.startswith(("wooden_", "golden_", "stone_")))
# Ordinary masonry is replaceable, but not part of the working scaffold stock.
SURPLUS_MASONRY = ("stone_bricks", "deepslate_bricks")
_PLAIN_FIELDS = frozenset({"name", "count", "slot"})
_PLAIN_TOOL_FIELDS = _PLAIN_FIELDS | {"durability", "durability_used"}
PRESSURE_SLOTS = 2
_TARGET_SLOTS = 4
_PICKUP_BACKOFF_S = 25.0
_PICKUP_BACKOFF_CAP_S = 300.0
_PICKUP_BACKOFF_MAX_HITS = 5  # The fifth hit reaches the 300s cap.
_PICKUP_WINDOW_S = 45.0
_PICKUP_BACKOFF_RADIUS = 3.0
_THROW_AXES = ((0, -1, 0.0), (-1, 0, pi / 2), (0, 1, pi), (1, 0, -pi / 2))


_WorldScope = tuple[str, int, int]


class _RecentDrop(NamedTuple):
    scope: _WorldScope
    pos: Point3
    drops: dict[str, tuple[int, float]]  # item -> (expected remaining count, drop time)
    hits: int
    until: float | None  # The first suspected pickup starts the site's cooldown.
    picked_up: frozenset[str] = frozenset()


_RECENT_DROPS: WeakKeyDictionary[State, _RecentDrop] = WeakKeyDictionary()
_THROW_AIMS: WeakKeyDictionary[State, tuple[_WorldScope, Cell, float, int]] = WeakKeyDictionary()
_NO_PICKUP = (0.0, frozenset())


def _observed_pos(state: State) -> Point3 | None:
    try:
        return feet_pos(state.st)
    except Replan:
        return None


def _nearby_drop(state: State, scope: _WorldScope, pos: Point3) -> _RecentDrop | None:
    recent = _RECENT_DROPS.get(state)
    if recent is not None and (
        recent.scope != scope or dist(pos, recent.pos) >= _PICKUP_BACKOFF_RADIUS
    ):
        del _RECENT_DROPS[state]
        return None
    return recent


def _remember_drop(state: State, scope: _WorldScope, pos: Point3, item: str, remaining: int) -> None:
    recent = _nearby_drop(state, scope, pos)
    now = monotonic()
    if recent is None:
        _RECENT_DROPS[state] = _RecentDrop(scope, pos, {item: (remaining, now)}, 0, None)
    elif recent.until is None or now < recent.until:
        if item not in recent.picked_up:
            recent.drops[item] = (remaining, now)
    else:
        # Start a new round without old pickup evidence, retaining the site anchor and hits.
        _RECENT_DROPS[state] = recent._replace(
            drops={item: (remaining, now)}, until=None, picked_up=frozenset(),
        )


def _pickup_status(state: State) -> tuple[float, frozenset[str]]:
    if state not in _RECENT_DROPS or (pos := _observed_pos(state)) is None:
        return _NO_PICKUP
    recent = _nearby_drop(state, state.world_scope(), pos)
    if recent is None:
        return _NO_PICKUP

    now = monotonic()
    # Emergency drops can add fresh evidence during a cooldown. Do not extend its deadline.
    returned = frozenset(item for item, (remaining, dropped_at) in recent.drops.items()
                         if now - dropped_at < _PICKUP_WINDOW_S and state.count(item) > remaining)
    if returned:
        for item in returned:
            del recent.drops[item]
        recent = recent._replace(picked_up=recent.picked_up | returned)
        if recent.until is None:
            hits = min(recent.hits + 1, _PICKUP_BACKOFF_MAX_HITS)
            delay = min(_PICKUP_BACKOFF_CAP_S, _PICKUP_BACKOFF_S * 2**(hits - 1))
            recent = recent._replace(hits=hits, until=now + delay)
            card_hit("C-942", f"检测到 {', '.join(sorted(returned))} 回吸，整站清包冷却 {delay:g} 秒")
            card_hit("C-402", "近站位满包且疑似吸回刚丢的杂物，暂缓再次清包")
        _RECENT_DROPS[state] = recent
    return (max(0.0, recent.until - now), recent.picked_up) if recent.until is not None else _NO_PICKUP


def pickup_backoff_remaining(state: State) -> float:
    """Observe recent pickup evidence and return the remaining site-wide delay."""
    return _pickup_status(state)[0]


def _emergency_tool_quotas(inv: Mapping) -> dict[str, int]:
    usable = {
        bare(row.get("name")) for row in chain(inv.get("items") or (), (inv.get("offhand"), inv.get("held")))
        if (isinstance(row, Mapping) and type(row.get("count")) is int and row["count"] > 0
            and (stack_remaining_durability(row) or 0) > 0)
    }
    quotas = {}
    for order in _EMERGENCY_TOOL_ORDERS:
        best = next((i for i, name in enumerate(order) if name in usable), len(order))
        for name in order[best + 1:]:
            if name in _LOW_TIER_TOOLS:
                quotas[name] = int(name == "stone_pickaxe")
    return quotas


def _split_bridge_offcut(totals: Mapping[str, int], keep: int) -> str | None:
    a, b = _BRIDGE_STONE
    qa, qb = totals.get(a, 0), totals.get(b, 0)
    if qa > 0 and qb > 0 and qa + qb <= keep and min(qa, qb) <= _BRIDGE_OFFCUT:
        return a if qa <= qb else b
    return None


def note_emergency_drop(state: State, item: str, count: int) -> None:
    if item in _EMERGENCY_MINING_KEEP or item in _LOW_TIER_TOOLS:
        card_hit("C-1103", f"紧急腾格丢弃新增候选 {item} ×{count}")
    elif item in _BRIDGE_STONE:
        totals = {name: state.count(name) for name in _BRIDGE_STONE}
        if item == _split_bridge_offcut(totals, 64) and count == totals[item]:
            card_hit("C-1103", f"保留主石料，整组丢弃零头 {item} ×{count}")


def select_junk(
    state: State, reservations: ReservationBook | None = None, *, aggressive: bool = False,
    shaft_seal: bool = False,
) -> list[tuple[str, int]]:
    """Return name-addressed drops within the explicit allowlist and carry quotas."""
    from ..loop.reserve import reserved_item_counts

    reserved = reserved_item_counts(state, reservations)
    inv = state.inventory
    tool_quotas = _emergency_tool_quotas(inv) if aggressive else {}
    quotas = _AGGRESSIVE_KEEP if aggressive else _KEEP
    masonry = SURPLUS_MASONRY if aggressive and inv.get("empty_slots") == 0 else ()
    totals: dict[str, int] = {}
    protected = set()
    for stack in inv.get("items") or ():
        if not isinstance(stack, Mapping):
            continue
        item = bare(stack.get("name"))
        if item not in quotas and item not in tool_quotas and item not in _BRIDGE_STONE and item not in masonry:
            continue
        count = stack.get("count")
        fields = _PLAIN_TOOL_FIELDS if item in tool_quotas else _PLAIN_FIELDS
        if (stack.keys() <= fields and type(count) is int and count > 0
                and (item not in tool_quotas or (stack_remaining_durability(stack) or 0) > 0)):
            totals[item] = totals.get(item, 0) + count
        else:
            # §4.13 cannot choose which same-name stack to drop.
            protected.add(item)
    for slot in ("held", "offhand"):
        stack = inv.get(slot)
        if isinstance(stack, Mapping):
            item = bare(stack.get("name"))
            if slot == "offhand" or item in tool_quotas or not stack.keys() <= _PLAIN_FIELDS:
                protected.add(item)

    free = {item: total - reserved.get(item, 0) for item, total in totals.items() if item not in protected}
    plan = []
    for item, qty in free.items():
        carry = tool_quotas.get(item, quotas.get(item))
        if carry is None:
            continue
        if not aggressive and item == "raw_copper" and qty > _POST_IRON_RAW_COPPER_KEEP:
            from .iron_gear import has_outgrown_copper  # iron_gear also uses select_junk.

            if has_outgrown_copper(state):
                carry = _POST_IRON_RAW_COPPER_KEEP
        if qty > carry:
            plan.append((item, qty - carry))
    keep = 64 if aggressive else 2 * 64
    offcut = _split_bridge_offcut(totals, keep) if aggressive else None
    for item in _BRIDGE_STONE:
        qty = max(0, free.get(item, 0))
        if item == offcut and qty == totals[item] and any(
            other != item and free.get(other, 0) > 0 for other in _BRIDGE_STONE
        ):
            plan.append((item, qty))
            continue
        retained = min(qty, keep)
        keep -= retained
        if qty > retained:
            plan.append((item, qty - retained))
    if keep == 0:  # Keep the entire emergency scaffold quota in unreserved working blocks.
        for item in masonry:
            if item not in quotas and (qty := free.get(item, 0)) > 0:
                plan.append((item, qty))
    if shaft_seal:
        plan = [(item, surplus) for item, qty in plan
                if (surplus := min(qty, max(0, free[item] - SHAFT_SEAL_CARRY.get(item, 0))))]
    # Prefer clearing whole item names over partial drops which may not free a slot.
    plan.sort(key=lambda row: (row[1] != totals[row[0]], row[1]))
    return plan


def bulk_slot_drop(plan: Iterable[tuple[str, int]]) -> tuple[str, int] | None:
    """Prefer one multi-slot throw over repeatedly freeing slots with small junk."""
    return max((row for row in plan if row[0] in BULK_BUILDING and row[1] >= _TARGET_SLOTS * 64),
               key=lambda row: row[1], default=None)


def _facing_axis(yaw: object) -> int | None:
    if type(yaw) in (float, int) and isfinite(yaw):
        return round((yaw % tau) / (pi / 2)) % 4
    return None


def _pre_throw_axis(state: State, scope: _WorldScope, cell: Cell, yaw: float) -> int | None:
    aim = _THROW_AIMS.get(state)
    if aim is not None and aim[:2] == (scope, cell) and abs(remainder(yaw - aim[2], tau)) < 0.01:
        return aim[3]
    return None


def _open_throw_yaw(
    ex: Executor, state: State, pos: Point3, yaw: object, *, prefer_flat: bool = False,
) -> tuple[float, float, int, bool | None] | None:
    """Return yaw, pitch, facing, and aim reason: rear (True), wall (False), pickup (None)."""
    if (facing := _facing_axis(yaw)) is None:
        return None

    def flat_clear(name: str | None) -> bool:
        info = BLOCK_TABLE.get(name)
        return info is not None and info.collision == "empty" and not info.fluid and not info.danger

    x, _, z = pos
    origin = block_cell(pos)
    bx, by, bz = origin
    fx, fz = bx, bz
    dx, dz = -sin(yaw), -cos(yaw)
    sx, sz = 1 if dx > 0 else -1, 1 if dz > 0 else -1
    tx = (fx + (sx > 0) - x) / dx if abs(dx) > 1e-9 else inf
    tz = (fz + (sz > 0) - z) / dz if abs(dz) > 1e-9 else inf
    ahead = []
    for _ in range(2):  # First two grid crossings within throw distance; no ray past the budget.
        if min(tx, tz) > 2:
            break
        if tx <= tz:
            fx += sx
            tx += 1 / abs(dx)
        else:
            fz += sz
            tz += 1 / abs(dz)
        ahead.extend(((fx, by, fz), (fx, by + 1, fz)))
    scope = state.world_scope()
    directions = tuple(_THROW_AXES[(facing + offset) % 4] for offset in (2, 1, 3, 0))  # Rear, sides, front.
    lanes = [
        (angle, pitch, tuple((bx + step * dx, by + dy, bz + step * dz) for step, dy in offsets))
        for pitch, offsets in (
            (0.0, ((1, 0), (1, 1), (2, 0), (2, 1))),
            # Extra headroom allows a steeper throw over the second riser.
            (0.60, ((0, 2), (1, 1), (1, 2), (1, 3), (2, 2))),
            (0.45, ((1, 1), (1, 2), (2, 2))),
            (-0.35, ((1, 0), (1, 1), (2, -1), (2, 0))),
        )
        for dx, dz, angle in directions
    ]
    names = section_names(ex.client, (*ahead, *(cell for _, _, lane in lanes for cell in lane)),
                          reason="清包抛投走廊快照", dimension=scope[0])

    def read_missing(cells: tuple[Cell, ...]) -> None:
        for cell, block in get_cached_blocks(ex, cells, state=state).items():
            names[cell] = bare(block.get("name"))

    # On a section miss, the first batch still covers only two columns ahead and two behind.
    missing = tuple(cell for cell in dict.fromkeys((*ahead, *lanes[0][2])) if cell not in names)
    if missing:
        read_missing(missing)

    wall_ahead = any((name := names.get(cell)) == OCCLUDED
                     or ((info := BLOCK_TABLE.get(name)) is not None and info.collision == "block")
                     for cell in ahead)
    if not wall_ahead:
        # Chained normal/aggressive cleanup and crafting must not reverse the previous throw.
        if _pre_throw_axis(state, scope, origin, yaw) is not None:
            return None
        angle, pitch, rear = lanes[0]
        if all(flat_clear(names.get(cell)) for cell in rear):
            if by < 0 and scope[0] == "overworld":
                return angle, pitch, facing, True
            roof = (bx, by + 2, bz)
            roof_name = names.get(roof)
            if roof_name is None:
                roof_name = bare(observe_block(ex, roof, require_snapshot=False).get("name"))
            if roof_name in SOLID_SUPPORT:
                return angle, pitch, facing, True
        if not prefer_flat:
            return None
    for angle, pitch, lane in lanes:
        if pitch != 0.0 and not wall_ahead:
            break
        clear = flat_clear if pitch == 0.0 else AIR.__contains__
        missing = tuple(cell for cell in lane if cell not in names)
        if missing:
            if any(cell in names and not clear(names[cell]) for cell in lane):
                continue
            read_missing(missing)
        if all(clear(names.get(cell)) for cell in lane):
            return angle, pitch, facing, False if wall_ahead else None
    return None


def aim_open_throw_direction(
    ex: Executor, state: State, *, scope: _WorldScope, epoch: int, after_pickup: bool = False,
):
    """Return the applied (yaw, pitch) after steering away from a wall or suspected pickup."""
    pos = _observed_pos(state)
    st = state.st
    prefer_flat = False
    if (after_pickup and pos is not None and scope[0] == "overworld" and st.get("on_ground")
            and not (st.get("in_water") or st.get("in_lava") or st.get("submerged")
                     or state.is_in_sealed_shelter())):
        from .mine_return import has_open_mine_ceiling

        prefer_flat = has_open_mine_ceiling(ex, pos)
    aim = _open_throw_yaw(ex, state, pos, st.get("yaw"), prefer_flat=prefer_flat) if pos is not None else None
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("抛投转向被安全状态或世界变更中断")
    if aim is None:
        return None
    yaw, pitch, facing, rear = aim
    try:
        turn = ex.look(yaw=yaw, pitch=pitch)
    except ApiError as err:
        if err.code != "unsupported_api":
            raise
        return None
    yield rec("look", turn, yaw=yaw, pitch=pitch)
    if turn.get("interrupted_by") or turn.get("dimension_changed"):
        raise Replan("抛投转向被安全状态或世界变更中断")
    if pitch > 0.0:
        card_hit("C-973", "抛投前抬头朝上阶梯转向")
    elif pitch < 0.0:
        card_hit("C-973", "抛投前低头朝下阶梯转向")
    # /look can return before Mineflayer sends the rotation on its next 50 ms physics tick.
    sleep(0.1)
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("抛投转向被安全状态或世界变更中断")
    _THROW_AIMS[state] = scope, block_cell(pos), yaw, facing
    if rear:
        card_hit("C-1015", "地下或有岩顶时前方未见阻挡，仍朝身后两格净空抛投")
    elif rear is None:
        card_hit("C-1020", "本站曾回吸，露天改朝确认畅通的方向水平抛投")
    elif pitch == 0.0:
        card_hit("C-942", "抛投前避开矿壁，转向两格通畅走廊")
    return yaw, pitch


def drop_with_pickup_tracking(ex: Executor, state: State, item: str, count: int, *, stop_on=None) -> dict:
    scope, epoch = state.world_scope(), ex._preempt_epoch
    pos = _observed_pos(state)
    remaining = state.count(item) - count
    receipt = ex.drop(item, count, stop_on=stop_on)
    # A confirmed action can outlive its caller if Safety aborts at the yield.
    if (pos is not None and not receipt.get("interrupted_by") and not receipt.get("dimension_changed")
            and state.world_scope() == scope and ex._preempt_epoch == epoch):
        _remember_drop(state, scope, pos, item, remaining)
    return receipt


class DropUnconfirmed(Replan):
    """A drop returned, but the bag did not confirm losing the requested items."""


def _leave_pickup_site(ex: Executor, state: State, *, scope: _WorldScope, epoch: int):
    # Lazy import: ore_ledger uses declutter for stationary ore pickup space.
    from .ore_ledger import _dry_edge, _preempted, _safe_status, _walk_edge

    st = state.st
    if not _safe_status(st, scope[0], grounded=True) or _preempted(ex, state, epoch):
        return False
    yaw = st.get("yaw")
    facing = _facing_axis(yaw)
    recent = _RECENT_DROPS.get(state)
    if facing is None or recent is None:
        return False
    origin = feet_pos(st)
    cell = block_cell(origin)
    bx, by, bz = cell
    # Our own /look can still be live. Use the working heading, not the toss heading.
    before_throw = _pre_throw_axis(state, scope, cell, yaw)
    if before_throw is not None:
        facing = before_throw
    evidence: dict[Cell, dict] = {}
    for offset in (1, 3, 2):  # Stay off the forward work lane.
        dx, dz, _ = _THROW_AXES[(facing + offset) % 4]
        path = []
        src = origin
        for step in range(1, 4):
            # §4.1 exact moves can finish 0.15 m short; bias candidate exit treads along the corridor.
            stride = step + 0.16 if step >= 2 else step
            dest = (bx + stride * dx + 0.5, by, bz + stride * dz + 0.5)
            if not _dry_edge(ex, src, dest, evidence):
                break
            path.append(dest)
            if step >= 2 and dist(dest, recent.pos) >= _PICKUP_BACKOFF_RADIUS:
                break
            src = dest
        if len(path) < 2 or dist(path[-1], recent.pos) < _PICKUP_BACKOFF_RADIUS:
            continue
        src = origin
        for dest in path:
            if not (yield from _walk_edge(ex, state, src, dest, dim=scope[0], scope=scope, epoch=epoch,
                                          reason="declutter_escape_pickup")):
                return False
            src = dest
        if dist(feet_pos(state.st), recent.pos) >= _PICKUP_BACKOFF_RADIUS:
            card_hit("C-1015", "满包回吸退避，沿已核验的干燥走廊换位后重试清包")
            return True
        return False
    return False


def drop_junk_in_place(
    ex: Executor, state: State, *, target_slots: int, protected: Collection[str] = (), aggressive: bool = False,
    allow_recent_pickup: bool = False, relocate_on_pickup: bool = False,
    allow_emergency_bypass: bool = True, stop_on=None, shaft_seal: bool = False,
):
    """Drop surplus within carry quotas; urgent clears can bypass the lock for other items."""
    scope, epoch = state.world_scope(), ex._preempt_epoch
    refresh_inventory(ex, state)
    slots = empty_slot_count(state)
    if slots is None or slots > PRESSURE_SLOTS:
        return
    attempted = set()
    avoid_first = set()
    aimed = False

    def check_context():
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or (shaft_seal and (
                (state.safety_intent or {}).get("severity") == "urgent" or state.has_contact_fire()
                or state.get_in_wall() is not None))):
            raise Replan("就地清包被安全状态或世界变更中断")

    while slots is not None and slots < target_slots:
        check_context()
        if not aimed:
            state.refresh_status(ex.client, max_age_s=0)
            check_context()
        plan = [row for row in select_junk(state, aggressive=aggressive, shaft_seal=shaft_seal)
                if row[0] not in attempted and row[0] not in protected]
        if not plan:
            return
        delay, picked_up = _pickup_status(state)
        avoid_first.update(picked_up)
        bypass = False
        if delay > 0 and not allow_recent_pickup:
            if aggressive and allow_emergency_bypass:
                other = [row for row in plan if row[0] not in picked_up]
                if other:
                    plan = other
                    bypass = True
        if delay > 0 and not allow_recent_pickup and not bypass:
            if not relocate_on_pickup or slots != 0:
                return
            relocate_on_pickup = False
            if not (yield from _leave_pickup_site(ex, state, scope=scope, epoch=epoch)):
                return
            aimed = False
            refresh_inventory(ex, state)
            slots = empty_slot_count(state)
            continue
        if not aimed:
            aimed = True
            aim = yield from aim_open_throw_direction(
                ex, state, scope=scope, epoch=epoch, after_pickup=bool(picked_up),
            )
            if aim is not None:
                refresh_inventory(ex, state)
                slots = empty_slot_count(state)
                continue
        first = plan[0]
        bulk = bulk_slot_drop(row for row in plan if row[0] not in avoid_first)
        item, count = bulk or next((row for row in plan if row[0] not in avoid_first), first)
        if bulk is not None or (not aggressive and item in BULK_BUILDING):
            card_hit("C-1059", f"清包按建材配额丢弃 {item} ×{count}")
        attempted.add(item)
        before = state.count(item)
        if aggressive:
            note_emergency_drop(state, item, count)
        check_context()
        receipt = drop_with_pickup_tracking(ex, state, item, count, stop_on=stop_on)
        yield rec("drop", receipt, item=item, count=count)
        if (receipt.get("interrupted_by") or receipt.get("dimension_changed")
                or state.world_scope() != scope or ex._preempt_epoch != epoch):
            raise Replan("就地清包被安全状态或世界变更中断")
        state.refresh_inventory(ex.client)
        remaining = state.count(item)
        if shaft_seal and before - remaining >= count:
            card_hit("C-1343", f"原 C-1330：井下原地丢弃 {item} ×{count}，保留封口存量")
        if before - remaining < count:
            raise DropUnconfirmed(f"丢弃 {item} 后背包未确认减少 {count} 个")
        if bypass:
            card_hit("C-1020", f"整站冷却中紧急清包，确认丢弃未回吸的 {item}")
        elif first[0] in avoid_first and item not in avoid_first:
            card_hit("C-1020", "再次清包优先丢弃未回吸的杂物")
        if not aggressive and item == "raw_copper":
            from .iron_gear import has_outgrown_copper

            if has_outgrown_copper(state):
                card_hit("C-832", f"铁后清包确认丢弃富余粗铜 {count} 个，剩余 {remaining} 个")
        new_slots = empty_slot_count(state)
        if aggressive:
            if item in SURPLUS_MASONRY and slots == 0 and new_slots is not None and new_slots > 0:
                card_hit("C-1120", f"满包清理富余砌块 {item} 后确认腾格")
            card_hit("C-837", f"按紧急配额清包，已丢弃 {item}")
            if item in ("sand", "gravel", "flint"):
                card_hit("C-926", f"按降低后的紧急配额丢弃 {count} 个 {item}")
        elif item in _MINING_BYPRODUCT_KEEP:
            card_hit("C-837", f"按新增矿副产物配额清包，已丢弃多余 {item}")
        slots = new_slots


@register
class DropJunk(Skill):
    name, goal = "drop_junk", "inventory:declutter"
    description = "背包将满时就地丢白名单杂物，保留配额、预留与特殊物品"

    @classmethod
    def blocked(cls, state: State) -> str:
        slots = empty_slot_count(state)
        if slots is None or slots > PRESSURE_SLOTS:
            return "背包未确认将满"
        if not select_junk(state) and not select_junk(state, aggressive=True):
            return "没有可安全丢弃的杂物"
        return "疑似在原地吸回刚丢的杂物，暂缓重复清包" if pickup_backoff_remaining(state) > 0 else ""

    def run(self, ex: Executor, state: State):
        dropped = False
        for step in drop_junk_in_place(ex, state, target_slots=_TARGET_SLOTS):
            dropped = dropped or step["op"] == "drop"
            yield step
        slots = empty_slot_count(state)
        if slots is not None and slots <= PRESSURE_SLOTS:
            for step in drop_junk_in_place(
                ex, state, target_slots=_TARGET_SLOTS, aggressive=True, allow_emergency_bypass=False,
            ):
                dropped = dropped or step["op"] == "drop"
                yield step
            if (after := empty_slot_count(state)) is not None and after > slots:
                card_hit("C-1069", f"常规清包后仍背包紧张，紧急配额将空槽从 {slots} 增至 {after}")
        if not dropped and empty_slot_count(state) == 0:
            card_hit("C-957", "就地清包未丢弃任何物品且背包仍满，改为冷却挂起")
            raise EnvBlocked(
                "背包仍满，当前没有可丢弃的杂物或正在吸回退避",
                missing_predicate="discardable_junk", searched_volume="已同步背包",
                wake_on="cooldown", retry_after_s=60.0,
            )
