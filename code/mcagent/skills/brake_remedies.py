"""Bounded repairs at a freshly observed, dry stance. Never retry the failed skill here."""
from __future__ import annotations

from collections import deque
from contextlib import closing
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .action_cell_backoff import attempt_cell_action, cell_action_blocked
from .base import Param, Skill, failure, rec
from .camp_plan import is_protected_cell
from .diamond_site import _standing_with
from .field import _fresh_block, _is_safe_support
from .items import AIR, bare, best_pickaxe
from .mining import CARDINALS, matches_fluid
from .nav import overlaps_player_aabb
from .night_shelter import hostile_clear
from .reach import settle_dry_landing
from .recipes import RECIPES, craft_bag_counts, craft_recipe, has_craft_materials
from .registry import register
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block
from .t_common import cell_point, place_station_cell
from .workstations import reclaim_field_station
from .world_memo import memo_for

_AIR = AIR - {"void_air"}
_PADS = ("cobblestone", "cobbled_deepslate", "dirt")
_STOP = ("hurt", "death")
_FURNACES = ("furnace", "blast_furnace")
_OWNED = WeakKeyDictionary()
_LOCAL_ERRORS = {
    "err_assertion", "place_failed", "no_support", "blocked_by_self", "out_of_reach", "protected_region",
    "unreachable_recent", "path_not_found", "stalled", "stalled_early", "target_solid", "no_window", "window_timeout",
}


def _above(cell, dy):
    return cell[0], cell[1] + dy, cell[2]


def _neighbors(cell):
    x, y, z = cell
    return ((x + dx, y, z + dz) for dx, dz in CARDINALS)

def _name(block):
    return "" if matches_fluid(block) else bare(block.get("name"))


class _Stance:
    def __init__(self, ex, state):
        self.ex, self.state = ex, state
        self.scope = state.world_scope()
        self.preempt = ex._preempt_epoch
        self.hurt = state.last_hurt_at

    def allowed(self, st):
        state = self.state
        return (state.world_scope() == self.scope and self.ex._preempt_epoch == self.preempt
                and state.last_hurt_at == self.hurt and st.get("pos") and st.get("on_ground") is True
                and st.get("ready") is not False and st.get("alive") is not False
                and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "is_sleeping"))
                and not state.in_safe_mode and not state.safety_intent and not state.get_active_escape()
                and state.get_in_wall() is None and not state.has_contact_fire(st) and hostile_clear(st, 8.0))

    def fresh(self):
        st = self.state.refresh_status(self.ex.client, max_age_s=0)
        return st if self.allowed(st) else None


def _observe(ex):
    blocks = {}

    def read(cell):
        if cell not in blocks:
            blocks[cell] = _fresh_block(ex, cell)
        return blocks[cell]

    return read


def _standing(read, cell):
    return (_name(read(cell)) != "void_air" and _name(read(_above(cell, 1))) != "void_air"
            and _standing_with(read, cell))


def _can_place(ex, st, cell, read, *, reach=DIG_EYE_REACH):
    return (_name(read(cell)) in _AIR and not is_protected_cell(cell)
            and not overlaps_player_aabb(st["pos"], cell)
            and any(_is_safe_support(_name(read(p))) for p in (_above(cell, -1), *_neighbors(cell)))
            and can_reach_block(ex, st, cell, reach=reach, reject_waterlogged=True, read_block=read))


def _local_error(err):
    code, extra = failure(err)
    return (code.lower() in _LOCAL_ERRORS and not extra.get("dimension_changed")
            and extra.get("cause") not in ("hurt", "death", "stop", "server_changed") and "抢占" not in str(err))


def _receipt_ok(result):
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("补条件动作被安全层或会话变更中断")


def _one_action(state, op, cell, call, **fields):
    try:
        result = attempt_cell_action(state, op, cell, call)
    except (ApiError, Replan) as err:
        if not _local_error(err):
            raise
        yield rec(op, pos=list(cell), error_code=failure(err)[0], **fields)
        return None
    yield rec(op, result, pos=list(cell), **fields)
    _receipt_ok(result)
    return result


def remember_own_station(state, kind, pos):
    """Record a confirmed placement before yielding, including when the consumer is preempted."""
    cell, dim = block_cell(pos), state.world_scope()[0]
    memo = memo_for(state)
    if not memo.is_camp_station(kind, cell, dimension=dim):
        memo.record_station(kind, cell, dimension=dim)
        _OWNED.setdefault(state, set()).add((dim, kind, cell))


def owns_station(state, kind, pos):
    return (state.world_scope()[0], kind, block_cell(pos)) in _OWNED.get(state, ())


def _station_cell(ex, state, st, kind, available):
    here = block_cell(st["pos"])
    read = _observe(ex)
    # A dry face also permits a supported placement if there is no floor below.
    cells = (p for dy in (0, 1, -1) for p in _neighbors(_above(here, dy)))
    dim = state.world_scope()[0]
    memo = memo_for(state)
    return next((p for p in cells if not cell_action_blocked(state, "place", p)
                 and not memo.is_camp_station(kind, p, dimension=dim)
                 and (available is None or available(p))
                 and _can_place(ex, st, p, read, reach=STATION_EYE_REACH)), None)


def place_own_station(ex, state, kind, *, available=None, allow_craft=True):
    """Place one portable station at a verified air cell. Only successful placements become owned."""
    if kind not in ("crafting_table", *_FURNACES):
        return None
    stance = _Stance(ex, state)
    if not (st := stance.fresh()) or state.is_in_sealed_shelter():
        return None
    inv = state.refresh_inventory(ex.client)
    if state.inventory_dirty:
        return None
    carried = bool(state.count(kind))
    if not carried and (not allow_craft or not has_craft_materials(kind, craft_bag_counts(state, inv))):
        return None
    cell = _station_cell(ex, state, st, kind, available)
    if cell is None:
        return None
    if not carried:
        if RECIPES[kind].requires_table:
            from .mine_return import _local_crafting_table

            table, _ = yield from _local_crafting_table(ex, state, can_supply=False, allow_walk=False)
            if table is None:
                table = yield from place_own_station(ex, state, "crafting_table")
                if table is None:
                    return None
        else:
            table = None

        def check_request():
            if not stance.fresh():
                raise Replan("准备临时工位时站位已不安全")
        try:
            yield from craft_recipe(ex, state, kind, table_pos=table, allow_slot_clear=False, check_request=check_request)
        except (ApiError, Replan):
            if table is not None:
                yield from reclaim_own_station(ex, state, "crafting_table", table)
            raise
        else:
            if table is not None:
                yield from reclaim_own_station(ex, state, "crafting_table", table)
        if not (st := stance.fresh()) or not state.count(kind):
            return None
        cell = _station_cell(ex, state, st, kind, available)
        if cell is None:
            return None
    with closing(place_station_cell(ex, state, kind, cell, record_station=False, retries=0, stop_on=_STOP)) as place:
        try:
            step = attempt_cell_action(state, "place", cell, lambda: next(place))
        except (ApiError, Replan) as err:
            if not _local_error(err):
                raise
            yield rec("place", item=kind, pos=list(cell), error_code=failure(err)[0])
            return None
    receipt = step["result"]
    placed = (not receipt.get("interrupted_by") and not receipt.get("dimension_changed")
              and receipt.get("placed") in (kind, f"minecraft:{kind}") and tuple(receipt.get("pos") or ()) == cell)
    if placed:
        remember_own_station(state, kind, cell)
        card_hit("C-783", "缺工位时放下背包自带工位" if carried else "缺工位时现合并放下临时工位")
    yield step
    _receipt_ok(receipt)
    if placed and (st := stance.fresh()) and _name(_fresh_block(ex, cell)) == kind:
        return cell
    return None


def reclaim_own_station(ex, state, kind, pos):
    """Take back only our temporary station; keep busy or unobservable furnaces in the memo."""
    cell = block_cell(pos)
    stance = _Stance(ex, state)
    key = stance.scope[0], kind, cell
    owned = _OWNED.get(state)
    if owned is None or key not in owned:
        return False
    state.refresh_inventory(ex.client)
    before = state.count(kind)

    def safe():
        st = stance.fresh()
        return (st and not state.inventory_dirty and not state.is_in_sealed_shelter()
                and _name(_fresh_block(ex, cell)) == kind
                and can_reach_block(ex, st, cell, reach=STATION_EYE_REACH, reject_waterlogged=True))
    if not safe() or (state.inventory.get("empty_slots") == 0 and not 0 < before < 64):
        return False

    def before_dig():
        state.refresh_inventory(ex.client)
        if kind not in _FURNACES:
            return bool(safe())
        if not safe() or not best_pickaxe(state):
            return False
        view = yield from _one_action(state, "window_view", cell,
                                      lambda: ex.window_view({"pos": list(cell)}, retries=0))
        return (view is not None and bare(view.get("window")) == kind
                and (view.get("info") or {}).get("burning") is False
                and all((view.get("sections") or {}).get(slot) == [] for slot in ("input", "fuel", "output"))
                and bool(safe()))

    reclaimed = yield from reclaim_field_station(
        ex, state, kind, cell, dimension=key[0], newly_placed=True, portable_table=kind == "crafting_table",
        before_dig=before_dig,
    )
    if reclaimed:
        owned.discard(key)
        if state.count(kind) > before:
            card_hit("C-783", "临时工位用完拆回背包")
            return True
    return False


def _move(ex, state, stance, dest):
    moved = yield from _one_action(state, "move_to", dest, lambda: ex.move_to(
        pos=cell_point(dest), rng=0, timeout=4, retries=0, stop_on=_STOP), reason="remedy_footing")
    st = stance.fresh()
    return bool(moved is not None and st and block_cell(st["pos"]) == dest)


def _take_pad(ex, state, stance, st, cell):
    if cell_action_blocked(state, "place", cell) or not _can_place(ex, st, cell, _observe(ex)):
        return False
    state.refresh_inventory(ex.client)
    if state.inventory_dirty or not (item := next((item for item in _PADS if state.count(item)), None)):
        return False
    result = yield from _one_action(state, "place", cell, lambda: ex.place(item, list(cell), stop_on=_STOP, retries=0), item=item)
    return bool(result is not None and stance.fresh() and _name(_fresh_block(ex, cell)) == item)


def _walkable(read, cell):
    return (_standing(read, cell) or (_name(read(_above(cell, -1))).endswith("_leaves")
            and all(_name(read(_above(cell, dy))) in _AIR for dy in (0, 1))))


def _footing_path(state, read, here):
    queue = deque([(here, ())])
    seen = {here}
    while queue:
        cell, path = queue.popleft()
        if path and _standing(read, cell):
            return path
        if len(path) == 4:
            continue
        for dest in _neighbors(cell):
            if dest not in seen and not cell_action_blocked(state, "move_to", dest) and _walkable(read, dest):
                seen.add(dest)
                queue.append((dest, (*path, dest)))
    return ()


def secure_footing(ex, state):
    """Fill verified air under a grounded edge stance or walk across short dry treads."""
    stance = _Stance(ex, state)
    if not (st := stance.fresh()) or state.is_in_sealed_shelter():
        return False
    here = block_cell(st["pos"])
    read = _observe(ex)
    if _standing(read, here):
        return True
    if all(_name(read(_above(here, dy))) in _AIR for dy in (0, 1)) and (
        yield from _take_pad(ex, state, stance, st, _above(here, -1))
    ):
        if _standing(_observe(ex), here):
            card_hit("C-783", "站位不稳时脚下垫块或挪到实地")
            return True
    if not _walkable(read, here):
        return False  # Grounded status alone cannot authorize walking from an unknown/empty support.
    for dest in _footing_path(state, _observe(ex), here):
        if not stance.fresh() or not _walkable(_observe(ex), dest) or not (yield from _move(ex, state, stance, dest)):
            return False
        here = dest
        if _standing(_observe(ex), here):
            card_hit("C-783", "站位不稳时脚下垫块或挪到实地")
            return True
    return False


def _pad_below_leaf(ex, state, stance, st, here, pad):
    # A leaf usually occludes the block directly beneath it. Use a same-height perch;
    # don't ask /place to click a hidden face or cut away our only support to expose it.
    read = _observe(ex)
    if _can_place(ex, st, pad, read):
        return (yield from _take_pad(ex, state, stance, st, pad))
    for neighbor in _neighbors(here):
        if not _walkable(read, neighbor) or cell_action_blocked(state, "move_to", neighbor):
            continue
        for path in ((neighbor,), *((neighbor, p) for p in _neighbors(neighbor) if p != here)):
            perch = path[-1]
            if (not _walkable(read, perch) or cell_action_blocked(state, "move_to", perch)
                    or not _can_place(ex, {**st, "pos": cell_point(perch)}, pad, read)):
                continue
            for dest in path:
                if not _walkable(_observe(ex), dest) or not (yield from _move(ex, state, stance, dest)):
                    return False
            fresh = stance.fresh()
            placed = fresh and (yield from _take_pad(ex, state, stance, fresh, pad))
            if _standing(_observe(ex), perch):
                return True  # Already on solid footing; don't walk back into the canopy.
            if not placed:
                return False
            for dest in (*reversed(path[:-1]), here):
                if not _walkable(_observe(ex), dest) or not (yield from _move(ex, state, stance, dest)):
                    return False
            return True
    return False


def leaf_descent(ex, state):
    """Cut only the current support leaf, with a confirmed landing at most three blocks down."""
    stance = _Stance(ex, state)
    for _ in range(16):
        if not (st := stance.fresh()) or state.is_in_sealed_shelter():
            return False
        here = block_cell(st["pos"])
        leaf = _above(here, -1)
        read = _observe(ex)
        if _standing(read, here):
            return True
        if not _name(read(leaf)).endswith("_leaves") or is_protected_cell(leaf):
            return False
        if any(_name(read(_above(here, dy))) not in _AIR for dy in (0, 1)):
            return False
        for depth in range(2, 6):
            floor = _above(here, -depth)
            floor_name = _name(read(floor))
            if floor_name in _AIR:
                continue
            if depth == 5 or not (_is_safe_support(floor_name) or floor_name.endswith("_leaves")):
                return False
            break
        else:
            floor = _above(here, -2)
            if not (yield from _pad_below_leaf(ex, state, stance, st, here, floor)):
                return False
            st = stance.fresh()
            if not st:
                return False
            if block_cell(st["pos"]) != here:
                return _standing(_observe(ex), block_cell(st["pos"]))
        # The placement and perch actions yielded. Recheck the whole short drop before cutting.
        land = _above(floor, 1)
        read = _observe(ex)
        if (not _name(read(leaf)).endswith("_leaves")
                or not (_is_safe_support(_name(read(floor))) or _name(read(floor)).endswith("_leaves"))
                or any(_name(read(_above(here, -d))) not in _AIR for d in range(2, here[1] - floor[1]))
                or cell_action_blocked(state, "dig", leaf)
                or not can_reach_block(ex, st, leaf, reject_waterlogged=True, read_block=read)):
            return False
        card_hit("C-783", "树冠上逐格挖叶下降")
        dug = yield from _one_action(state, "dig", leaf, lambda: ex.dig(
            list(leaf), collect=False, tool="hand", stop_on=_STOP, retries=0), reason="remedy_leaf_descent")
        if not dug:
            return False
        landed = settle_dry_landing(ex, state)
        if not stance.allowed(landed) or block_cell(landed["pos"]) != land or not _walkable(_observe(ex), land):
            return False
    return False


def dig_in_shelter_fallback(ex, state):
    from .night_shelter import NightShelter, is_night_shelter_window, shelter_at_stance

    st = state.refresh_status(ex.client, max_age_s=0)
    skill = NightShelter()
    if not is_night_shelter_window(st) or shelter_at_stance(state, st) is not None or not skill.can_start(state):
        return False
    skill.prefer_pit = True
    card_hit("C-783", "无平地改挖坑躲夜")
    yield from skill.run(ex, state)
    return not skill.verify_done(state, {})


@register
class RemedyCondition(Skill):
    name = "remedy_condition"
    description = "缺工位、脚下不稳或无平地时，原地执行一次安全前置补救"
    params = {"condition": Param(str, "失败条件", choices=("crafting_table", "furnace", "footing", "leaves", "pit"))}
    goal = "remedy:{condition}"

    @classmethod
    def blocked(cls, state):
        return "仅由确定性的失败补救调度派发"

    def run(self, ex, state):
        condition = self.args["condition"]
        if condition in ("crafting_table", "furnace"):
            repaired = yield from place_own_station(ex, state, condition)
        else:
            repair = {"footing": secure_footing, "leaves": leaf_descent, "pit": dig_in_shelter_fallback}[condition]
            repaired = yield from repair(ex, state)
        if not repaired:
            raise Replan(f"未能安全补齐条件 {condition}")
