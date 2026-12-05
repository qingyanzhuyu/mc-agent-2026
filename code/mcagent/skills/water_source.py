"""Search hints for an Overworld bucket trip. A hint is never permission to scoop."""
from itertools import chain

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .items import bare
from .landmark_nav import SURFACE_LAVA_MIN_Y
from .mine_return import has_open_mine_ceiling, is_in_known_mine
from .observations import observe_block
from .sightline import block_cell, eye_to_block_dist
from .world_memo import is_water_bucket_source, memo_for, water_source_rank

WATER_TYPES = ("water", "water_cauldron")
WATER_SEARCH_RADIUS = 96
# The old "same layer" band. It is only used to explain why a deep surface lead is taken.
WATER_SAME_LAYER_DROP = 12
# A hilltop stance routinely stands 28~46 blocks above the valley lake it can still walk
# down to. The 12-block band rejected every visible source from such a spawn; ep-001060
# t=0.2 dropped 8 open level-0 lakes 28~51 below and ended the bucket errand in 0.2s.
# Mine water keeps its own route through the recorded shaft, so the floor stays at 50.
WATER_CAST_DROP = 48
_BANK_RADIUS = 5
_BANK_OFFSETS = sorted(
    ((dx, dz) for dx in range(-_BANK_RADIUS, _BANK_RADIUS + 1)
     for dz in range(-_BANK_RADIUS, _BANK_RADIUS + 1)
     if 0 < dx * dx + dz * dz <= _BANK_RADIUS * _BANK_RADIUS),
    key=lambda offset: offset[0] ** 2 + offset[1] ** 2,
)


def is_water_source(block):
    return is_water_bucket_source(bare(block.get("name")), block.get("properties"))


def verified_water_source(ex, state, pos, dimension):
    block = observe_block(ex, pos, force=True)
    name = bare(block.get("name"))
    if is_water_source(block):
        if name != "water" or not memo_for(state).water_source_blocked(pos, dimension=dimension):
            return block
    elif (name not in ("", "unknown", "occluded", "void_air")
          and (name != "water" or (block.get("properties") or {}).get("level") is not None)):
        # A drained cell is not a route failure; let the next scan choose a live neighbor.
        memo_for(state).forget_seen("water", pos, dimension=dimension)
    return None


def remembered_water(state):
    memo, status = memo_for(state), state.st
    dim = state.world_scope()[0]
    y = status["pos"][1]
    entries = memo.query("water", dimension=dim)
    exact = sorted((e for e in entries if e.water_confirmed_at is not None and water_source_rank(e, y) < 3),
                   key=lambda e: (water_source_rank(e, y), eye_to_block_dist(status, e.pos)))
    legacy = sorted(chain(
        (e.pos for e in entries if e.water_confirmed_at is None),
        memo.biome_or_landmark_positions("water_source|river|ocean|lake|lush_caves|dripstone_caves", dimension=dim),
    ), key=lambda p: eye_to_block_dist(status, p))
    return dict.fromkeys(chain((e.pos for e in exact),
                               (p for p in legacy if not memo.water_source_blocked(p, dimension=dim))))


def remember_scoop(ex, state, pos, block):
    memo = memo_for(state)
    dim = state.world_scope()[0]
    if bare(block.get("name")) == "water":
        stance = state.st["pos"]
        if is_in_known_mine(state, stance, require_record=True):
            access = "mine"
        else:
            access = "surface" if has_open_mine_ceiling(ex, stance) else "local"
        memo.confirm_water_source(pos, dimension=dim, access=access)
    else:
        memo.mark_reachable(pos, dimension=dim, category="water", block="water_cauldron")
        memo.record_landmark("water_source", pos, dimension=dim, meta={"block": "water_cauldron"})
    card_hit("C-1219", "确认水桶入包，登记取水位置")


def cast_water_floor(departure_y: float) -> int:
    """Deepest water a surface bucket errand may walk down to from this stance."""
    return max(SURFACE_LAVA_MIN_Y, int(departure_y) - WATER_CAST_DROP)


def cast_water_ledger(state):
    """Ledger water a surface errand can walk to, keeping the open-water floor.

    Confirmed same-layer cells stay first (``remembered_water`` already orders them), then
    a hilltop can still descend to the valley lake instead of declaring the bag undrinkable.
    A deeper cell only counts with its own surface scan row: mine water and bare cave biome
    hints keep the recorded-shaft route instead of a doomed surface walk.
    """
    memo, dim = memo_for(state), state.world_scope()[0]
    departure_y = state.st["pos"][1]
    floor, same_layer = cast_water_floor(departure_y), int(departure_y) - WATER_SAME_LAYER_DROP
    entries = {entry.pos: entry for entry in memo.query("water", dimension=dim)}
    reachable = []
    for cell in remembered_water(state):
        if cell[1] >= same_layer:
            reachable.append(cell)
        elif (cell[1] >= floor and (entry := entries.get(cell)) is not None
              and entry.water_access != "mine"):
            reachable.append(cell)
    if deep := [p for p in reachable if p[1] < same_layer]:
        card_hit("C-1569", f"备水按露天水位线放入 {len(deep)} 个低 {departure_y - min(p[1] for p in deep):g} 格的台账水岸")
    return reachable


def surface_water_stands(source):
    """Probe the waterline outward; landmark navigation verifies each dry stand."""
    x, y, z = source
    return [(x + dx, y + dy, z + dz) for dx, dz in _BANK_OFFSETS
            for dy in (1, 0, 2, -1, 3, -2, 4)]


def scan_surface_water(ex, state):
    """§3.3 typed scan of exposed level-zero water; no approach to flowing water."""
    status = state.refresh_status(ex.client, max_age_s=0)
    if not state.ready or not status.get("pos") or state.world_scope()[0] != "overworld":
        raise Replan("地表找水前区块未就绪或维度变化")
    scope, epoch = state.world_scope(), ex._preempt_epoch
    try:
        found = ex.client.find_blocks(types=["water"], radius=WATER_SEARCH_RADIUS,
                                      limit=64, properties={"level": 0})
    except ApiError as exc:
        if exc.code in ("not_ready", "not_loaded"):
            raise Replan("地表找水时区块尚未就绪") from exc
        raise
    after = state.refresh_status(ex.client, max_age_s=0)
    if (not state.ready or state.world_scope() != scope or ex._preempt_epoch != epoch
            or after.get("pos") != status.get("pos") or after.get("health", 20) < status.get("health", 20)):
        raise Replan("地表找水期间站位或安全状态变化")
    stance_y = int(status["pos"][1])
    min_y, same_layer = cast_water_floor(stance_y), stance_y - WATER_SAME_LAYER_DROP
    rows, deep = [], []
    rejected = 0
    for row in found.get("blocks") or ():
        if not row.get("pos") or bare(row.get("name")) != "water" or not is_water_source(row):
            continue
        cell = block_cell(row["pos"])
        if cell[1] < min_y:
            rejected += 1
            continue
        rows.append((cell, row.get("properties"), row.get("dist")))
        if cell[1] < same_layer:
            deep.append(cell)
    if rejected:
        card_hit("C-1245", f"地表找水跳过 {rejected} 个低于 Y={min_y} 的静水格")
    if deep:
        # A mountain spawn sees its lakes 28+ blocks below; walking downhill is normal.
        card_hit("C-1569", f"地表找水接受 {len(deep)} 个低于站位 {stance_y - min(p[1] for p in deep)} 格的露天静水")
    memo = memo_for(state)
    memo.record_water_scan(rows, dimension=scope[0])
    return {cell for cell, _, _ in rows if not memo.water_source_blocked(cell, dimension=scope[0])}
