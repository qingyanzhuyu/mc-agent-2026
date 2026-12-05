"""C-1529: bucket and obsidian work piggybacked on diamond-layer mining.

The diamond layer already remembers hundreds of level-0 lava sources in `memo.lava_pools`.
`fill_lava_bucket` only searched the live five-block scan or a full expedition, so a
camp or a covered branch twenty blocks from a recorded source produced no progress.
These helpers turn the nearest confirmed source into one bounded enclosed tunnel and
pour a spare water bucket on a neighbouring source after the bucket is full.
They never start a separate surface expedition.
"""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure
from .interaction import use_item_on
from .items import AIR, SOLID_SUPPORT, bare
from .lava_tunnel import lava_tunnel_range
from .mining_terrain import mining_blocks
from .sightline import DIG_EYE_REACH, block_cell, eye_pos, eye_to_block_dist, ray_clear_to_point
from .world_memo import memo_for

# The diamond layer is the natural piggyback window; a surface lake or the Nether is not.
OPPORTUNITY_MAX_Y = 20
_BUCKET_INGOTS = 3
_CAST_GOAL = "story/form_obsidian"
_LAVA_NAMES = frozenset({"lava", "flowing_lava"})


def _status_rank(pool) -> int:
    return {"good": 0, "confirmed": 1, "untested": 2}.get(pool.status, 3)


def diamond_layer_sources(state, status) -> list[tuple[float, tuple[int, int, int], object]]:
    """Confirmed level-0 sources reachable by one bounded tunnel, nearest first.

    `LavaPool.sources` is populated only by a fresh read of a lava block whose
    `level` is 0 (or a full cauldron); flowing cells are leads and stay out.
    """
    if bare(status.get("dimension") or "overworld") != "overworld" or not status.get("pos"):
        return []
    origin = block_cell(status["pos"])
    memo = memo_for(state)
    rows = []
    for pool in memo.lava_pools(dimension="overworld", origin=status):
        for source in pool.sources:
            if memo.lava_cooling(source) or not lava_tunnel_range(origin, source):
                continue
            rows.append((eye_to_block_dist(status, source), source, pool))
    rows.sort(key=lambda row: (_status_rank(row[2]), row[0], row[1]))
    return rows


def diamond_layer_lava_opportunity(state, status):
    """The one source an opportunistic trip would use, or None."""
    rows = diamond_layer_sources(state, status)
    return rows[0] if rows else None


def _sealed_mine_corridor(state, status=None) -> bool:
    """C-1574: inside a sealed mine the recorded treads are the only dry retreat."""
    info = state.get_sealed_shelter()
    status = state.st if status is None else status
    pos = status.get("pos")
    return bool(
        isinstance(info, dict) and info.get("kind") == "mine" and pos
        and info.get("scope") == state.world_scope()
        and block_cell(pos) in (info.get("mine_cells") or {})
    )


def bucket_kit_blocker(state, status=None) -> str:
    if state.count("bucket"):
        return ""
    if state.count("water_bucket") or state.count("iron_ingot") >= _BUCKET_INGOTS:
        if state.count("water_bucket") and _sealed_mine_corridor(state, status):
            card_hit("C-1574", "封口矿道内保留水桶，不倒水淹没唯一退路")
            return "封口矿道内倒水会淹没唯一退路，需先离开或另备空桶"
        return ""
    return "没有空桶、水桶或三块铁锭"


def opportunistic_lava_blocker(state, status) -> str:
    """Why the piggybacked lava trip cannot start now; empty means it can."""
    if not status.get("pos") or status.get("alive") is False or status.get("ready") is False:
        return "角色状态尚未就绪"
    if bare(status.get("dimension") or "overworld") != "overworld":
        return "当前维度不是主世界"
    if block_cell(status["pos"])[1] >= OPPORTUNITY_MAX_Y:
        return "不在钻石层"
    if state.count("lava_bucket"):
        return "已有岩浆桶"
    if reason := bucket_kit_blocker(state, status):
        return reason
    if diamond_layer_lava_opportunity(state, status) is None:
        return "钻石层 24 格内没有已确认静止岩浆源"
    return ""


def _empty_water_bucket(ex, state):
    """Empty the bucket only into a verified basin that cannot flood nearby treads."""
    status = state.refresh_status(ex.client, max_age_s=0)
    if not status.get("pos") or state.count("water_bucket") < 1:
        return False
    if _sealed_mine_corridor(state, status):
        # C-1574: a poured source spreads along the one-wide tread and wets the stance,
        # then the recorded retreat cannot be walked or unsealed.
        card_hit("C-1574", "封口矿道内不倒空水桶，保留唯一退路")
        return False
    stance = block_cell(status["pos"])
    sx, sy, sz = stance
    nearby = [(sx + dx, sy + dy, sz + dz) for dx in range(-2, 3) for dz in range(-2, 3)
              for dy in (0, -1) if dx or dz]
    lava_columns = {source[::2] for row in diamond_layer_sources(state, status) for source in (row[1],)}
    def sides(cell):
        return tuple((cell[0] + dx, cell[1], cell[2] + dz) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))

    probes = [cell for pos in nearby
              for cell in (pos, (pos[0], pos[1] - 1, pos[2]), (pos[0], pos[1] + 1, pos[2]), *sides(pos))]
    snapshot = mining_blocks(ex, probes, force=True)
    eye = eye_pos(status)
    rejected_spill = False

    def name(cell):
        return bare(snapshot.get(cell, {}).get("name"))

    for pos in nearby:
        x, y, z = pos
        if (pos[::2] in lava_columns or name(pos) not in AIR
                or name((x, y - 1, z)) not in SOLID_SUPPORT or name((x, y + 1, z)) not in AIR):
            continue
        walls = tuple(map(name, sides(pos)))
        if not all(wall in SOLID_SUPPORT for wall in walls):
            if not rejected_spill and _LAVA_NAMES.isdisjoint(walls):
                card_hit("C-1577", "倒水位虽有干燥实底，但侧向不封闭，拒绝淹湿矿道")
                rejected_spill = True
            continue
        if (eye_to_block_dist(status, pos) > DIG_EYE_REACH
                or not ray_clear_to_point(ex, eye, (x + 0.5, y + 0.01, z + 0.5))):
            continue
        empty, full = state.count("bucket"), state.count("water_bucket")
        yield from use_item_on(ex, state, list(pos), "water_bucket", stop_on=("hurt", "death"))
        state.refresh_inventory(ex.client)
        if state.count("bucket") == empty + 1 and state.count("water_bucket") == full - 1:
            card_hit("C-1529", f"在 {pos} 的干燥实底旁倒掉备用整桶水，腾出空桶装岩浆")
            return True
        raise Replan("倒水后未确认空桶入包，停止顺路装浆")
    return False


def _craft_bucket(ex, state) -> bool:
    from .mine_return import ensure_crafting_table_ready
    from .recipes import craft_recipe

    before = state.count("bucket")
    try:
        table = yield from ensure_crafting_table_ready(ex, state, local_only=True)
        if table is None:
            return False
        yield from craft_recipe(ex, state, "bucket", goal_qty=before + 1, table_pos=table)
    except Replan as err:
        _, detail = failure(err)
        if detail.get("interrupted_by") or "抢占" in str(err):
            raise
        return False
    state.refresh_inventory(ex.client)
    return state.count("bucket") > before


def ensure_opportunity_bucket(ex, state) -> bool:
    """Get an empty bucket locally: reuse, pour out spare water, or smelt-free craft."""
    if state.count("bucket"):
        return True
    if state.count("water_bucket"):
        if (yield from _empty_water_bucket(ex, state)):
            return True
        card_hit("C-1529", "附近没有可安全倒水的干燥实底，保留水桶等下次")
        return False
    if state.count("iron_ingot") >= _BUCKET_INGOTS:
        if (yield from _craft_bucket(ex, state)):
            card_hit("C-1529", "钻石层就地用三块铁锭补一只空桶")
            return True
        card_hit("C-1529", "近场没有可用工作台，暂不合桶")
    return False


def fill_opportunity_source(ex, state, source) -> bool:
    """Fill from one recorded source, in reach first and otherwise by one short tunnel."""
    from .iron_lava import try_fill_mine_lava
    from .lava_expedition import try_opportunistic_route

    status = state.refresh_status(ex.client, max_age_s=0)
    if eye_to_block_dist(status, source) <= DIG_EYE_REACH:
        if (yield from try_fill_mine_lava(ex, state, status, sources=(source,), reach=DIG_EYE_REACH,
                                          bucket_attempt=True)):
            card_hit("C-1529", "钻石层营地附近实见静止岩浆源，就地复核后装桶")
            return True
    arrival = yield from try_opportunistic_route(ex, state, source)
    if arrival is None:
        return False
    if (yield from try_fill_mine_lava(ex, state, arrival, sources=(source,), reach=DIG_EYE_REACH,
                                      bucket_attempt=True)):
        card_hit("C-1529", "封闭短巷在源格隔一格处停下，挡流封口后只露正面一格装桶")
        return True
    return False


def cast_opportunity_obsidian(ex, state, *, exclude=()) -> bool:
    """C-1529 ②: with a spare water bucket, cast obsidian on a neighbouring source."""
    completed = {bare(adv) for adv in state.completed_advancements}
    if not state.count("water_bucket") or state.count("obsidian") or _CAST_GOAL in completed:
        return False
    status = state.refresh_status(ex.client, max_age_s=0)
    if not status.get("pos") or block_cell(status["pos"])[1] >= OPPORTUNITY_MAX_Y:
        return False
    rows = [row for row in diamond_layer_sources(state, status) if row[1] not in exclude]
    if not rows:
        return False
    from .nether_mining import try_cast_mine_obsidian

    before = state.count("obsidian")
    try:
        yield from try_cast_mine_obsidian(ex, state, status, 1, sources=[row[1] for row in rows])
    except EnvBlocked:
        return False
    if state.count("obsidian") > before or _CAST_GOAL in {bare(adv) for adv in state.completed_advancements}:
        card_hit("C-1529", "装完岩浆顺手在邻格源面上浇水成黑曜石并收回水")
        return True
    return False


def run_opportunistic_lava(ex, state, *, cast=True) -> bool:
    """One piggybacked diamond-layer trip: prepare a bucket, tunnel, fill, maybe cast."""
    status = state.refresh_status(ex.client, max_age_s=0)
    if state.count("lava_bucket"):
        # The bucket is already done; still use a spare water bucket on a nearby source.
        return (yield from cast_opportunity_obsidian(ex, state)) if cast else False
    if opportunistic_lava_blocker(state, status):
        return False
    if not (yield from ensure_opportunity_bucket(ex, state)):
        return False
    fresh = state.refresh_status(ex.client, max_age_s=0)
    opportunity = diamond_layer_lava_opportunity(state, fresh)
    if opportunity is None:
        return False
    distance, source, _pool = opportunity
    y = block_cell(fresh["pos"])[1]
    card_hit("C-1529", f"钻石层 Y={y} 顺路取浆：{distance:.1f} 格外有已确认静止源，修封闭短巷")
    if not (yield from fill_opportunity_source(ex, state, source)):
        return False
    card_hit("C-1529", "顺路在钻石层矿道装到岩浆桶")
    if cast:
        yield from cast_opportunity_obsidian(ex, state, exclude=(source,))
    return True


__all__ = [
    "OPPORTUNITY_MAX_Y",
    "bucket_kit_blocker", "cast_opportunity_obsidian", "diamond_layer_lava_opportunity",
    "diamond_layer_sources", "ensure_opportunity_bucket", "fill_opportunity_source",
    "opportunistic_lava_blocker", "run_opportunistic_lava",
]
