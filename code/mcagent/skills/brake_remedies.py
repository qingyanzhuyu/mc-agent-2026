"""Bounded repairs at a freshly observed, dry stance. Never retry the failed skill here."""
from __future__ import annotations

from collections import deque
from contextlib import closing
from time import sleep
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan, State
from .action_cell_backoff import attempt_cell_action, cell_action_blocked
from .base import Param, Skill, failure, rec
from .camp_plan import is_protected_cell
from .diamond_site import _standing_with
from .field import _fresh_block, _is_safe_support
from .items import AIR, PASSABLE_COVER, bare, best_pickaxe
from .mining import _thin_snow, matches_fluid
from .nav import overlaps_player_aabb
from .night_shelter import hostile_clear
from .reach import settle_dry_landing
from .recipes import RECIPES, craft_bag_counts, craft_recipe, has_craft_materials
from .registry import register
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, cardinal_neighbors
from .t_common import cell_point, place_station_cell
from .workstations import reclaim_field_station
from .world_memo import memo_for

_AIR = AIR - {"void_air"}
_PADS = ("cobblestone", "cobbled_deepslate", "dirt")
_MAX_LEAF_DROP = 3
_MAX_LEAF_FALLBACK_DROP = 5  # Four air cells plus the removed leaf: at most 2 HP of fall damage.
_MIN_LEAF_FALLBACK_HP = 10.0
_STOP = ("hurt", "death")
_FURNACES = ("furnace", "blast_furnace")
_OWNED = WeakKeyDictionary()
_LOCAL_ERRORS = {
    "err_assertion", "place_failed", "no_support", "blocked_by_self", "out_of_reach", "protected_region",
    "unreachable_recent", "path_not_found", "stalled", "stalled_early", "target_solid", "no_window", "window_timeout",
    "dig_unconfirmed",
}


def canopy_landing_failed(reason: str) -> bool:
    return "树冠脱困短阶" in reason or "安全落点" in reason


def can_remedy_locally(state: State, condition: str, *, reason: str = "") -> bool:
    """Reject known blockers from cached state; the remedy still verifies terrain at execution."""
    if condition not in ("crafting_table", "furnace", "leaves", "footing"):
        return True
    if state.is_in_sealed_shelter():
        card_hit("C-904", f"封口避难洞内不派 {condition} 补救")
        return False
    if condition in ("crafting_table", "furnace"):
        if not state.count(condition) and not has_craft_materials(
            condition, craft_bag_counts(state, state.inventory or {}),
        ):
            card_hit("C-904", f"缺少 {condition} 及其合成原料，不派工位补救")
            return False
    elif condition == "leaves" and canopy_landing_failed(reason) and not any(state.count(item) for item in _PADS):
        card_hit("C-904", "树冠短降未确认且缺垫块，不派挖叶补救")
        return False
    return True


def _above(cell, dy):
    return cell[0], cell[1] + dy, cell[2]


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


def _gravity_standing(read, cell):
    """A stance on a dry sand/gravel deposit whose own column reaches a solid floor."""
    from .mine_exit_steps import intact_gravity_footing

    stance = {p: read(p) for p in (cell, _above(cell, -1), _above(cell, 1))}
    return intact_gravity_footing(lambda cells: {p: read(p) for p in cells}, cell, stance)


def _can_place(ex, st, cell, read, *, reach=DIG_EYE_REACH):
    return (_name(read(cell)) in _AIR and not is_protected_cell(cell)
            and not overlaps_player_aabb(st["pos"], cell)
            and any(_is_safe_support(_name(read(p))) for p in (_above(cell, -1), *cardinal_neighbors(cell)))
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
        code, _ = failure(err)
        if code.lower() == "dig_unconfirmed":
            card_hit("C-1035", "挖掘未获确认，记作单格失败而非中断补救")
        yield rec(op, pos=list(cell), error_code=code, **fields)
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
    cells = (p for dy in (0, 1, -1) for p in cardinal_neighbors(here, dy=dy))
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


def _leaf(name):
    return name.endswith("_leaves")


def _move(ex, state, stance, dest, *, is_canopy=_leaf):
    st = stance.fresh()
    read = _observe(ex)
    if not st or not _walkable_step(read, here := block_cell(st["pos"]), dest, is_canopy=is_canopy):
        return False
    moved = yield from _one_action(state, "move_to", dest, lambda: ex.move_to(
        pos=cell_point(dest), rng=0, timeout=4, retries=0, stop_on=_STOP), reason="remedy_footing")
    st = stance.fresh()
    if moved is None or not st or block_cell(st["pos"]) != dest:
        return False
    if dest[1] > here[1]:
        card_hit("C-877", "借邻格实心方块上一级，离开受阻树冠")
    if _name(read(_above(dest, -1))).endswith("_leaves") and _name(read(dest)) not in _AIR:
        card_hit("C-819", "踏过有薄雪或干燥地被的承重邻叶")
    return True


def _take_pad(ex, state, stance, st, cell):
    if cell_action_blocked(state, "place", cell) or not _can_place(ex, st, cell, _observe(ex)):
        return False
    state.refresh_inventory(ex.client)
    if state.inventory_dirty or not (item := next((item for item in _PADS if state.count(item)), None)):
        return False
    result = yield from _one_action(state, "place", cell, lambda: ex.place(item, list(cell), stop_on=_STOP, retries=0), item=item)
    return bool(result is not None and stance.fresh() and _name(_fresh_block(ex, cell)) == item)


def _passable_feet(block):
    name = _name(block)
    return name in _AIR or name in PASSABLE_COVER or (name == "snow" and _thin_snow(block))


def _walkable(read, cell, *, is_canopy=_leaf):
    return (_standing(read, cell) or (is_canopy(_name(read(_above(cell, -1))))
            and _passable_feet(read(cell)) and _name(read(_above(cell, 1))) in _AIR))


def _walkable_step(read, origin, dest, *, is_canopy=_leaf):
    dy = dest[1] - origin[1]
    if dy not in (0, 1) or _above(dest, -dy) not in cardinal_neighbors(origin):
        return False
    if dy == 0:
        return _walkable(read, dest, is_canopy=is_canopy)
    return (_standing(read, dest)
            and all(_name(read(cell)) in _AIR
                    for cell in (dest, _above(dest, 1), _above(origin, 1), _above(origin, 2))))


def _clearable_feet(state, cell, block):
    return (_name(block) not in _AIR and _passable_feet(block) and block.get("diggable") is not False
            and not is_protected_cell(cell) and not cell_action_blocked(state, "dig", cell))


def _clear_leaf_cover(ex, state, stance, st, cell, read, *, is_canopy):
    if (not _clearable_feet(state, cell, read(cell)) or not _walkable(read, cell, is_canopy=is_canopy)
            or not can_reach_block(ex, st, cell, reject_waterlogged=True, read_block=read)):
        return None
    card_hit("C-819", "原地清除脚格薄雪或干燥地被，再复核落点或垫块视线")
    cleared = yield from _one_action(state, "dig", cell, lambda: ex.dig(
        list(cell), collect=False, tool="hand", stop_on=_STOP, retries=0), reason="remedy_leaf_cover")
    if not cleared:
        return None
    st = stance.fresh()
    if not st or block_cell(st["pos"]) != cell:
        return None
    read = _observe(ex)
    if _name(read(cell)) not in _AIR or not _walkable(read, cell, is_canopy=is_canopy):
        return None
    return st


def _footing_path(state, read, here):
    queue = deque([(here, ())])
    seen = {here}
    while queue:
        cell, path = queue.popleft()
        if path and _standing(read, cell):
            return path
        if len(path) == 4:
            continue
        for dest in cardinal_neighbors(cell):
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
    if _gravity_standing(read, here):
        card_hit("C-1571", "干燥砂砾/沙层下方承重已核验，原地站位无需再补脚格")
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
        if not (yield from _move(ex, state, stance, dest)):
            return False
        here = dest
        if _standing(_observe(ex), here):
            card_hit("C-783", "站位不稳时脚下垫块或挪到实地")
            return True
    return False


def _drop_support(name, is_canopy):
    return _is_safe_support(name) or is_canopy(name)


def _drop_floor(read, here):
    # The floor is one cell below the landing feet.
    for depth in range(2, _MAX_LEAF_FALLBACK_DROP + 2):
        floor = _above(here, -depth)
        if _name(read(floor)) not in _AIR:
            return floor
    return None


def _leaf_perch_paths(state, read, here, *, allow_cell, is_canopy):
    def steps(origin):
        for dy in (0, 1):
            for dest in cardinal_neighbors(origin, dy=dy):
                if ((allow_cell is None or allow_cell(dest)) and not cell_action_blocked(state, "move_to", dest)
                        and _walkable_step(read, origin, dest, is_canopy=is_canopy)):
                    yield dest

    for neighbor in steps(here):
        yield (neighbor,)
        for dest in steps(neighbor):
            if dest != here:
                yield neighbor, dest


def _pad_or_find_leaf_drop(ex, state, stance, st, here, pad, *, allow_cell, is_canopy):
    # Prefer a shorter drop to placing a block and returning across the canopy.
    read = _observe(ex)
    pad_plan = ((), False) if pad is not None and _can_place(ex, st, pad, read) else None
    for path in _leaf_perch_paths(state, read, here, allow_cell=allow_cell, is_canopy=is_canopy):
        perch = path[-1]
        if pad is None and _name(read(perch)) not in _AIR:
            continue  # A failed cover clear needs an uncovered exit, not another blocked stance.
        exit_perch = _standing(read, perch)
        if not exit_perch and not is_protected_cell(_above(perch, -1)):
            floor = _drop_floor(read, perch)
            exit_perch = (floor is not None and perch[1] - floor[1] - 1 <= _MAX_LEAF_DROP
                          and _drop_support(_name(read(floor)), is_canopy))
        if exit_perch:
            break
        if pad is not None and pad_plan is None:
            perched = {**st, "pos": cell_point(perch)}
            if _can_place(ex, perched, pad, read):
                pad_plan = path, False
            elif _clearable_feet(state, perch, read(perch)) and _can_place(
                ex, perched, pad, lambda p: {"name": "air"} if p == perch else read(p),
            ):
                # This is only a route candidate. Dig, then verify the real sightline in _take_pad.
                pad_plan = path, True
    else:
        if pad_plan is None:
            return False
        path, clear_cover = pad_plan
        exit_perch = False
        state.refresh_inventory(ex.client)
        if state.inventory_dirty or not any(state.count(item) for item in _PADS):
            return False

    for dest in path:
        if not (yield from _move(ex, state, stance, dest, is_canopy=is_canopy)):
            return False
    if exit_perch:
        if pad is not None:
            card_hit("C-819", "原列落差过大，换到已确认实底或可短降的邻格")
        return True  # Replan the descent from this perch, not from the original leaf.
    if not (fresh := stance.fresh()):
        return False
    if path and _standing(_observe(ex), path[-1]):
        return True
    if clear_cover:
        fresh = yield from _clear_leaf_cover(ex, state, stance, fresh, path[-1], _observe(ex), is_canopy=is_canopy)
        if not fresh:
            return False
    if not (yield from _take_pad(ex, state, stance, fresh, pad)):
        return False
    if path:
        for dest in (*reversed(path[:-1]), here):
            if not (yield from _move(ex, state, stance, dest, is_canopy=is_canopy)):
                return False
    return True


def leaf_descent(ex, state, *, allow_cell=None, is_canopy=_leaf):
    """Cut the current canopy support only above a confirmed short, dry landing."""
    stance = _Stance(ex, state)
    for _ in range(16):
        if not (st := stance.fresh()) or state.is_in_sealed_shelter():
            return False
        here = block_cell(st["pos"])
        if allow_cell is not None and not allow_cell(here):
            return False
        leaf = _above(here, -1)
        read = _observe(ex)
        if _standing(read, here):
            return True
        if not is_canopy(_name(read(leaf))) or is_protected_cell(leaf):
            return False
        if _name(read(_above(here, 1))) not in _AIR:
            return False
        if _name(read(here)) not in _AIR:
            cleared = yield from _clear_leaf_cover(ex, state, stance, st, here, read, is_canopy=is_canopy)
            read = _observe(ex)
            if not cleared:
                st = stance.fresh()
                if (not st or block_cell(st["pos"]) != here or not _walkable(read, here, is_canopy=is_canopy)
                        or not (yield from _pad_or_find_leaf_drop(
                            ex, state, stance, st, here, None, allow_cell=allow_cell, is_canopy=is_canopy))):
                    return False
                card_hit("C-1035", "脚格地被未清除，改走已核实的无覆盖出口")
                continue  # Leave the uncleared column intact; replan from the dry exit.
            st = cleared
        floor = _drop_floor(read, here)
        if floor is not None and not _drop_support(_name(read(floor)), is_canopy):
            return False
        drop = here[1] - floor[1] - 1 if floor is not None else None
        fall_damage = 0
        if drop is None or drop > _MAX_LEAF_DROP:
            pad = _above(here, -2)
            if (yield from _pad_or_find_leaf_drop(ex, state, stance, st, here, pad,
                                                 allow_cell=allow_cell, is_canopy=is_canopy)):
                if not (st := stance.fresh()):
                    return False
                if block_cell(st["pos"]) != here:
                    continue
                if floor is not None:
                    card_hit("C-819", "原列实底超出安全落差，以已放置垫块缩短落差")
                floor = pad
            else:
                if (drop is None or not (st := stance.fresh()) or block_cell(st["pos"]) != here
                        or (st.get("health") or 0) < _MIN_LEAF_FALLBACK_HP):
                    return False
                fall_damage = drop - _MAX_LEAF_DROP
        # The placement and perch actions yielded. Recheck the whole short drop before cutting.
        land = _above(floor, 1)
        read = _observe(ex)
        if (not is_canopy(_name(read(leaf))) or is_protected_cell(leaf)
                or any(_name(read(_above(here, dy))) not in _AIR for dy in (0, 1))
                or not _drop_support(_name(read(floor)), is_canopy)
                or any(_name(read(_above(here, -d))) not in _AIR for d in range(2, here[1] - floor[1]))
                or cell_action_blocked(state, "dig", leaf)
                or not can_reach_block(ex, st, leaf, reject_waterlogged=True, read_block=read)):
            return False
        if fall_damage:
            card_hit("C-877", "无短降路线或可用垫块，确认干燥落点及血量后破原位脚叶")
        card_hit("C-783", "树冠上逐格挖叶下降")
        dug = yield from _one_action(state, "dig", leaf, lambda: ex.dig(
            list(leaf), collect=False, tool="hand", stop_on=_STOP, retries=0), reason="remedy_leaf_descent")
        if not dug:
            return False
        if fall_damage:
            delays = (0.12, 0.16, 0.22, 0.20)
            landed = settle_dry_landing(ex, state, delays=delays)
            if stance.allowed(landed) and block_cell(landed["pos"]) == here:
                # §4.2 acknowledges the block edit, potentially before the first falling tick.
                sleep(delays[0])
                landed = settle_dry_landing(ex, state, delays=delays)
            if (landed.get("health") or 0) + fall_damage + 1e-6 < st["health"]:
                return False
            hurt_at = state.last_hurt_at
            if hurt_at > stance.hurt:
                hurt = state.get_recent_hurt() or {}
                if hurt.get("source") not in ("fall", "minecraft:fall") or not (
                    0 < (hurt.get("damage") or 0) <= fall_damage
                ):
                    return False
                stance.hurt = hurt_at
        else:
            landed = settle_dry_landing(ex, state)
        if (not stance.allowed(landed) or block_cell(landed["pos"]) != land
                or not _walkable(_observe(ex), land, is_canopy=is_canopy)):
            return False
    return False


def dig_in_shelter_fallback(ex, state, *, max_wait_s: float = 600.0):
    from .night_shelter import NightShelter, is_night_shelter_window, shelter_at_stance

    st = state.refresh_status(ex.client, max_age_s=0)
    skill = NightShelter(max_wait_s=max_wait_s)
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
