"""Local terrain gates for diamond prospecting and nearby workstation access."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .canopy_escape import CanopyRouteUnavailable, DescendCanopy, _canopy
from .field import SOLID_SURFACE_STANCE, LocalMoveMiss, move_local, scan_blocks
from .items import AIR, MINE_WORKSTATION_FLOORS, PASSABLE_COVER, PLACEABLE_BLOCKS, bare
from .mine_shaft import _same_descent_context, find_natural_cave_breach_cells
from .mining import (
    SOLID_SUPPORT, STAIR_GRAVITY_BLOCKS, _mine_column_cells, _thin_snow, cuttable_ground_cover,
    cuttable_stair_gravity, matches_fluid, safe_mine_column,
)
from .mining_terrain import has_mining_view, mining_block, mining_blocks, section_mining_blocks
from .nav import overlaps_player_aabb
from .night_shelter import is_night_shelter_window
from .sightline import DIG_EYE_REACH, block_cell, block_center, can_reach_block, feet_pos, foot_center
from .voxel_cache import client_get_blocks_batch, has_batch_get_blocks, track_local_mutation

Cell = tuple[int, int, int]
CARDINALS = ((1, 0), (0, 1), (-1, 0), (0, -1))
DIAMOND_ORES = frozenset(("diamond_ore", "deepslate_diamond_ore"))
CONTAINERS = frozenset(("chest", "trapped_chest", "barrel"))
_STABLE = SOLID_SUPPORT | frozenset(PLACEABLE_BLOCKS) | DIAMOND_ORES | MINE_WORKSTATION_FLOORS | {"bedrock", "obsidian"}
_TUNNEL_LIGHTS = frozenset({"torch", "wall_torch"})
_FLUID = {"water", "flowing_water", "lava", "flowing_lava", "bubble_column",
          "seagrass", "tall_seagrass", "kelp", "kelp_plant"}
_FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_PATCH_AIR = AIR - {"void_air"}
_PATCH_BLOCKS = ("cobblestone", "cobbled_deepslate", *(
    name for name in PLACEABLE_BLOCKS if name in SOLID_SUPPORT and name not in {"cobblestone", "cobbled_deepslate"}
))
_PLACE_VETOES = {"place_failed", "no_support", "occupied", "out_of_reach", "blocked_by_self",
                 "protected_region", "not_loaded", "missing_item", "no_los", "los_blocked", "use_window_api"}


@dataclass(slots=True)
class _DescentRejection:
    reason: str = "unobserved"
    repairs: tuple[Cell, ...] = ()


def _above(cell: Cell, dy: int) -> Cell:
    x, y, z = cell
    return x, y + dy, z


def _dry_name(block: dict) -> str:
    name = bare(block.get("name"))
    if name in _FLUID or (block.get("properties") or {}).get("waterlogged") in (True, "true"):
        return ""
    return name


def _unconfirmed_block(block: dict) -> bool:
    """C-1554: a cell with no name is unread; void air stays a known hazard."""
    return not bare(block.get("name"))


def _standing(ex, cell: Cell, *, snapshot=None, force=False) -> bool:
    if snapshot is None:
        snapshot = section_mining_blocks(ex, (_above(cell, dy) for dy in (-1, 0, 1)), force=force)
    return _standing_with(lambda pos: mining_block(ex, pos, force=force, snapshot=snapshot), cell)


def _standing_with(read_block, cell: Cell, *, unknown_ok: bool = False) -> bool:
    floor_block = read_block(_above(cell, -1))
    floor = _dry_name(floor_block)
    if not (unknown_ok and _unconfirmed_block(floor_block)) and floor not in _STABLE:
        return False
    foot_block = read_block(cell)
    feet = _dry_name(foot_block)
    thin_snow = feet == "snow" and _thin_snow(foot_block)
    if (not (unknown_ok and _unconfirmed_block(foot_block))
            and feet not in AIR and feet not in PASSABLE_COVER and feet not in _TUNNEL_LIGHTS
            and not thin_snow):
        return False
    head_block = read_block(_above(cell, 1))
    if not (unknown_ok and _unconfirmed_block(head_block)) and _dry_name(head_block) not in AIR:
        return False
    if thin_snow:
        card_hit("C-776", "雪层或格边站位确认承重")
    if feet in PASSABLE_COVER:
        card_hit("C-383", "脚格为可通行地被，确认承重和头部净空后允许采钻站位")
    if floor in MINE_WORKSTATION_FLOORS:
        card_hit("C-640", "钻石线核验整格工位承重")
    return True


def _edge_support(ex, pos, *, snapshot, force=False) -> Cell | None:
    """A neighboring full block can support grounded feet straddling a grid edge."""
    x, y, z = origin = block_cell(pos)
    nearby = [(x + dx, y, z + dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1)
              if (dx or dz) and overlaps_player_aabb(pos, (x + dx, y, z + dz))]
    if not nearby:
        return None
    floor = _dry_name(mining_block(ex, _above(origin, -1), snapshot=snapshot, force=force))
    feet = mining_block(ex, origin, snapshot=snapshot, force=force)
    foot_name = _dry_name(feet)
    if (not (floor in AIR or _canopy(floor))
            or not (foot_name in AIR or foot_name in PASSABLE_COVER or (foot_name == "snow" and _thin_snow(feet)))
            or _dry_name(mining_block(ex, _above(origin, 1), snapshot=snapshot, force=force)) not in AIR):
        return None
    snapshot = section_mining_blocks(ex, (_above(cell, dy) for cell in nearby for dy in (-1, 0, 1)), force=force)
    for cell in sorted(nearby, key=lambda cell: math.dist(pos, block_center(cell))):
        if _standing(ex, cell, snapshot=snapshot, force=force):
            return cell
    return None


class DiamondStanceUnconfirmed(Replan):
    """The actor is not confirmed on a usable footing."""


class DiamondStanceBlocked(EnvBlocked):
    """No usable local footing found during recovery."""


_SETTLE_POLLS = 5
_SETTLE_DELAY_S = 0.12
_UNSAFE_STANCE = "钻石线未确认当前维度、站立承重或干燥地面，请先回到安全站位"


def _stance_hazard(status: dict) -> bool:
    return any(status.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))


def _grounded_dry_status(status: dict, dimension: str | None) -> bool:
    pos = status.get("pos")
    current_dimension = bare(status.get("dimension"))
    return bool(
        pos and len(pos) == 3 and current_dimension
        and (dimension is None or current_dimension == dimension)
        and status.get("ready") is True and status.get("alive") is True
        and status.get("on_ground") is True and not _stance_hazard(status)
    )


def _settled_status(ex, state, dimension: str | None) -> dict:
    status = state.refresh_status(ex.client, max_age_s=0)
    for _ in range(_SETTLE_POLLS):
        if (status.get("on_ground") is True or status.get("ready") is not True
                or status.get("alive") is not True
                or _stance_hazard(status)):
            break
        time.sleep(_SETTLE_DELAY_S)
        status = state.refresh_status(ex.client, max_age_s=0)
    if not _grounded_dry_status(status, dimension):
        raise DiamondStanceUnconfirmed(_UNSAFE_STANCE)
    return status


def _safe_status(ex, state, dimension: str | None = None, *, force=False) -> dict:
    status = _settled_status(ex, state, dimension)
    pos = feet_pos(status)
    cell = block_cell(pos)
    snapshot = section_mining_blocks(ex, (_above(cell, dy) for dy in (-1, 0, 1)), force=force)
    if not _standing(ex, cell, snapshot=snapshot, force=force):
        if _edge_support(ex, pos, snapshot=snapshot, force=force) is None:
            raise DiamondStanceUnconfirmed(_UNSAFE_STANCE)
        card_hit("C-776", "雪层或格边站位确认承重")
    return status


def ensure_stable_diamond_stance(
    ex, state, dimension: str | None = "overworld", radius: int = 4, *, before_move=None, status=None,
):
    """Recover only a grounded, dry starting stance; never move to settle mid-cut."""
    if status is None:
        status = _settled_status(ex, state, dimension)
    pos = feet_pos(status)
    origin = block_cell(pos)
    snapshot = section_mining_blocks(ex, (_above(origin, dy) for dy in (-1, 0, 1)))
    if _standing(ex, origin, snapshot=snapshot):
        return status

    dimension = bare(status["dimension"])
    scope, epoch = state.world_scope(), ex._preempt_epoch

    def check_start(current):
        if not _same_descent_context(ex, state, scope, epoch):
            raise Replan("采钻换位期间角色状态变化或安全抢占")
        if not _grounded_dry_status(current, dimension) or block_cell(current["pos"]) != origin:
            raise DiamondStanceUnconfirmed(_UNSAFE_STANCE)
        if before_move is not None:
            before_move(current)

    def move_to_stand(stand):
        # The radius is measured between columns, not from the fractional start position.
        yield from move_local(ex, state, foot_center(stand), rng=0, max_distance=radius + 1,
                              retries=0, check_start=check_start)
        checked = _safe_status(ex, state, dimension)
        if block_cell(checked["pos"]) != stand:
            raise DiamondStanceUnconfirmed("钻石线短移后未确认在目标站位")
        return checked

    if (edge := _edge_support(ex, pos, snapshot=snapshot)) is not None:
        # Mining trails use integer treads. Center over the actual support before cutting.
        checked = yield from move_to_stand(edge)
        card_hit("C-776", "雪层或格边站位确认承重")
        return checked

    floor = _dry_name(mining_block(ex, _above(origin, -1), snapshot=snapshot))
    descent_miss = None
    if (floor and floor not in _STABLE and dimension == "overworld"
            and not is_night_shelter_window(status) and not state.is_in_sealed_shelter()):
        check_start(status)
        try:
            yield from DescendCanopy().run(ex, state, landing_floors=_STABLE)
        except CanopyRouteUnavailable as exc:
            # A partial descent can change the search level and starting column.
            status = _settled_status(ex, state, dimension)
            origin = block_cell(status["pos"])
            check_start(status)
            if _standing(ex, origin, force=True):
                card_hit("C-863", "短降未报成功，鲜读已确认实底站位")
                return status
            descent_miss = exc
            card_hit("C-863", "树冠短降失败，改查同层半径内实底")
        else:
            checked = _safe_status(ex, state, dimension)
            if not _standing(ex, block_cell(checked["pos"])):
                raise DiamondStanceUnconfirmed("短降后未确认实底中心站位，暂缓采钻")
            card_hit("C-776", "树冠上先下树再起步采钻")
            return checked

    x, y, z = origin
    candidates = sorted(
        ((x + dx, y, z + dz) for dx in range(-radius, radius + 1)
         for dz in range(-radius, radius + 1) if 0 < dx * dx + dz * dz <= radius * radius),
        key=lambda cell: math.dist(status["pos"], foot_center(cell)),
    )
    snapshot = section_mining_blocks(
        ex, (_above(cell, dy) for cell in candidates for dy in (-1, 0, 1)),
        dimension=dimension, force=True,
    )

    for stand in candidates:
        if _standing(ex, stand, snapshot=snapshot):
            try:
                checked = yield from move_to_stand(stand)
            except LocalMoveMiss:
                if descent_miss is None:
                    raise
                check_start(_settled_status(ex, state, dimension))
                continue
            card_hit("C-531", "起手承重未通过，短移后确认稳定干燥站位")
            return checked

    if descent_miss is not None:
        card_hit("C-863", "短降和同层实底换位均不可用，挂起采钻")
        if _canopy(floor):
            card_hit("C-861", "树冠无安全短降路线，挂起本区采钻并让位外迁")
            raise DiamondStanceBlocked(
                f"采钻未确认树冠短降落点：{descent_miss}", missing_predicate="solid_ground",
                searched_volume="树冠短阶和安全落点", wake_on="chunk_moved",
            ) from descent_miss
        detail = f"；短降未找到实底：{descent_miss}"
    else:
        card_hit("C-531", "附近无稳定站位，按当前脚格挂起采钻")
        detail = ""
    raise DiamondStanceBlocked(
        f"钻石线当前站位及 {radius} 格内无稳定干燥地面{detail}",
        missing_predicate=SOLID_SURFACE_STANCE, searched_volume=f"同层半径 {radius} 格",
        wake_on="cooldown" if descent_miss is not None else "cell_or_inventory_changed",
        retry_after_s=30.0 if descent_miss is not None else 0.0,
    )


def _in_reach(ex, stand, target: Cell, *, reach: float) -> bool:
    """Conservative straight sight line within the local interaction budget."""
    return can_reach_block(
        ex,
        stand,
        target,
        reach=reach,
        passable=AIR,
        reject_waterlogged=True,
        face_fallback=False,
    )


def _safe_excavation(
    ex, origin: Cell, cuts, protected, *, landing: Cell | None = None, unknown_ok: bool = False,
) -> bool:
    return _observe_excavation(ex, origin, cuts, protected, landing=landing, unknown_ok=unknown_ok) is not None


def _descent_obstruction(read, landing: Cell, cuts, protected, *, repair, known_air, unknown_ok=False):
    """Identify a veto and, only if no other veto exists, the exact cells that could clear it."""
    support, roof, *column = _mine_column_cells(landing)
    floor_block = read(support)
    floor = _dry_name(floor_block)
    ceiling = read(roof)
    ceiling_name = _dry_name(ceiling)
    ceiling_unread = unknown_ok and _unconfirmed_block(ceiling)
    for cut in cuts:
        block = read(cut)
        name = _dry_name(block)
        if not name:
            if unknown_ok and _unconfirmed_block(block):
                continue
            return _DescentRejection("cut_fluid" if bare(block.get("name")) else "unobserved")
        if cuttable_stair_gravity(name, block):
            if ceiling_name not in SOLID_SUPPORT and not ceiling_unread:
                return _DescentRejection("roof")
        elif name not in AIR and not (
            (name in SOLID_SUPPORT and block.get("diggable") is not False) or cuttable_ground_cover(name, block)
        ):
            return _DescentRejection(f"cut_not_solid:{name}")
        if name == "void_air" and not unknown_ok:
            return _DescentRejection("unobserved")
    if not ceiling_unread and ceiling_name not in SOLID_SUPPORT | _PATCH_AIR and not cuttable_ground_cover(
        ceiling_name, ceiling,
    ):
        return _DescentRejection("roof")
    holes = []
    reason = None
    if floor not in SOLID_SUPPORT and not (unknown_ok and _unconfirmed_block(floor_block)):
        if floor not in _PATCH_AIR or support in protected:
            return _DescentRejection("support")
        reason = "landing_air"
        holes.append(support)
    for cell in column[3:]:
        block = read(cell)
        raw = bare(block.get("name"))
        name = _dry_name(block)
        if unknown_ok and _unconfirmed_block(block):
            continue
        if name in ("", "void_air") or matches_fluid(block):
            return _DescentRejection("face_fluid" if raw and raw != "void_air" else "unobserved")
        elif (repair and cell not in known_air and cell not in protected
              and (name == "cave_air" or (name == "air" and ceiling_name in SOLID_SUPPORT))
              # An intact wall cannot be plugged from this tread; preserve the ordinary
              # dry-stair choice until the face is open. Fluid never gets this exception.
              and _dry_name(read((landing[0], cell[1], landing[2]))) in _PATCH_AIR):
            reason = reason or "face_air"
            holes.append(cell)
    if reason is None:
        return None
    if repair and holes:
        # Never build a tread over liquid or an unobserved block immediately below it.
        below = _dry_name(read(_above(support, -1)))
        if not below or below == "void_air":
            holes.clear()
    return _DescentRejection(reason, tuple(holes) if repair else ())


def _patch_descent_faces(ex, state, origin: Cell, landing: Cell, repairs: tuple[Cell, ...], *, guard):
    """Place only nominated support/face cells from the unchanged, grounded tread."""
    if not repairs:
        return False
    state.refresh_inventory(ex.client)
    if sum(state.count(item) for item in _PATCH_BLOCKS) < 8:
        return False
    for cell in repairs:
        status = _safe_status(ex, state, "overworld", force=True)
        if block_cell(status["pos"]) != origin or not guard(status):
            return False
        if (overlaps_player_aabb(status["pos"], cell)
                or not can_reach_block(ex, status, cell, reach=DIG_EYE_REACH, reject_waterlogged=True)):
            return False
        block = mining_block(ex, cell, force=True)
        if bare(block.get("name")) not in _PATCH_AIR:
            return False
        item = next((name for name in _PATCH_BLOCKS if state.count(name) > 0), None)
        if item is None:
            return False
        pos = list(cell)
        try:
            with track_local_mutation(ex, state, cell, kind="place"):
                receipt = ex.place(item, pos=pos, stop_on=("hurt", "death"), retries=0)
        except Replan as exc:
            code, detail = failure(exc)
            if (code not in _PLACE_VETOES or detail.get("interrupted_by")
                    or detail.get("dimension_changed") or "抢占" in str(exc)):
                raise
            yield rec("place", pos=pos, item=item, reason="diamond_stair_patch", error_code=code)
            return False
        yield rec("place", receipt, pos=pos, item=item, reason="diamond_stair_patch")
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("下探补洞期间中断或切换维度")
        status = _safe_status(ex, state, "overworld", force=True)
        if (block_cell(status["pos"]) != origin or not guard(status)
                or _dry_name(mining_block(ex, _above(landing, -2), force=True)) in ("", "void_air")
                or _dry_name(mining_block(ex, cell, force=True)) != item):
            return False
        state.refresh_inventory(ex.client)
    return True


def _observe_excavation(
    ex, origin: Cell, cuts, protected, *, landing: Cell | None = None, force: bool = False,
    rejected: _DescentRejection | None = None, repair=False, known_air=(), unknown_ok: bool = False,
) -> dict[Cell, dict] | None:
    """Return the validated block observations, or None if this cut is unsafe."""
    def reject(reason, repairs=()):
        if rejected is not None:
            rejected.reason, rejected.repairs = reason, repairs
        return None

    preserved = {_above(cell, dy) for cell in {origin, *protected} for dy in (-1, 0, 1)}
    cuts = set(cuts)
    if cuts & preserved:
        return reject("protected")
    stances = {origin, *protected[-2:]}
    probe = [_above(cell, dy) for cell in stances for dy in (-1, 0, 1)]
    for x, y, z in cuts:
        probe.append((x, y, z))
        probe.extend((x + dx, y + dy, z + dz) for dx, dy, dz in _FACES)
    section_backed = has_mining_view(ex)
    if section_backed:
        if landing is not None:
            probe.extend(_mine_column_cells(landing))
        snapshot = section_mining_blocks(ex, probe, force=force)
        batch = mining_blocks(ex, probe, force=force, snapshot=snapshot)
    elif has_batch_get_blocks(ex.client):
        snapshot = None
        if landing is not None:
            probe.extend(_mine_column_cells(landing))
        batch = client_get_blocks_batch(ex.client, probe, use_cache=not force)
    else:
        snapshot, batch = None, {}

    def read_blk(cell):
        if cell not in batch:
            batch[cell] = mining_block(ex, cell, force=True, snapshot=snapshot)
        return batch[cell]

    for cell in stances:
        if not _standing_with(read_blk, cell, unknown_ok=unknown_ok):
            return reject("support")
    if landing is not None:
        if rejected is not None:
            issue = _descent_obstruction(read_blk, landing, cuts, preserved, repair=repair,
                                         known_air=known_air, unknown_ok=unknown_ok)
            if issue is not None:
                return reject(issue.reason, issue.repairs)
        gravity_cuts = any(_dry_name(read_blk(cut)) in STAIR_GRAVITY_BLOCKS for cut in cuts)
        skip_column = False
        column_blocks = batch if section_backed else None
        if unknown_ok:
            # C-1554: an unread column may be cut onward; known fluid/support still vetoes.
            column_blocks = {cell: read_blk(cell) for cell in _mine_column_cells(landing)}
            if any(_unconfirmed_block(block) for block in column_blocks.values()):
                issue = _descent_obstruction(read_blk, landing, cuts, preserved, repair=False,
                                             known_air=known_air, unknown_ok=True)
                if issue is not None:
                    return reject(issue.reason, issue.repairs)
                skip_column = True
        try:
            if not skip_column and not safe_mine_column(
                ex, landing, blocks=column_blocks, force=force, ground_cover=True, gravity_cuts=gravity_cuts,
            ):
                return reject("landing_column")
        except ApiError as exc:
            if exc.code != "not_loaded":
                raise
            return reject("unobserved")
    for cut in cuts:
        x, y, z = cut
        above = _above(cut, 1)
        roof = read_blk(above)
        roof_name = _dry_name(roof)
        if not (unknown_ok and _unconfirmed_block(roof)) and roof_name not in _STABLE | AIR and not (
            landing is not None and (
                cuttable_ground_cover(roof_name, roof) or (above in cuts and cuttable_stair_gravity(roof_name, roof))
            )
        ):
            return reject("roof")
        for dx, dy, dz in _FACES:
            face = read_blk((x + dx, y + dy, z + dz))
            if unknown_ok and _unconfirmed_block(face):
                continue
            if not _dry_name(face):
                return reject("face_fluid")
        block = read_blk(cut)
        allowed = AIR | SOLID_SUPPORT if landing is not None else DIAMOND_ORES
        name = _dry_name(block)
        if unknown_ok and _unconfirmed_block(block):
            continue
        if (name not in allowed or (name not in AIR and block.get("diggable") is False)) and not (
            landing is not None and (cuttable_ground_cover(name, block) or cuttable_stair_gravity(name, block))
        ):
            return reject(f"cut_not_solid:{name}")
    return batch


def _nearby(ex, state, kinds, *, radius: int, limit: int) -> list[Cell]:
    observed = scan_blocks(ex, state, kinds, radius=radius, limit=limit)
    origin = observed.get("origin")
    return sorted((tuple(hit["pos"]) for hit in observed["blocks"]),
                  key=lambda target: (math.dist(origin, foot_center(target)), target))


def cave_tread(ex, stand, known_air, *, snapshot=None):
    body = (stand, _above(stand, 1))
    return any(_dry_name(mining_block(ex, cell, snapshot=snapshot)) == "cave_air" for cell in body) or bool(
        find_natural_cave_breach_cells(ex, body, known_air=known_air, check_enclosed_air=False),
    )


def _approach(ex, state, target: Cell, status, *, dimension: str, protected, known_air=None):
    """Use the current stance or try observed dry cardinal footholds beside it."""
    if _in_reach(ex, status, target, reach=DIG_EYE_REACH):
        return status
    x, y, z = block_cell(status["pos"])
    stances = [(x + dx, y, z + dz) for dx, dz in CARDINALS]
    snapshot = section_mining_blocks(ex, (_above(cell, dy) for cell in stances for dy in (-1, 0, 1)))
    missed_stance = False

    def outside_cave(stand, *, evidence=None):
        if known_air is None or not cave_tread(ex, stand, known_air, snapshot=evidence):
            return True
        card_hit("C-1259", "跳过通向天然洞腔的钻矿观察站位")
        return False

    for stand in stances:
        next_stance = {"pos": foot_center(stand), "sneaking": bool(status.get("sneaking"))}
        if not (_standing(ex, stand, snapshot=snapshot)
                and _in_reach(ex, next_stance, target, reach=DIG_EYE_REACH)
                and _safe_excavation(ex, stand, (target,), protected)
                and outside_cave(stand, evidence=snapshot)):
            continue
        if missed_stance:
            card_hit("C-771", "钻矿观察站位未到达，改试另一处已核验站位")
        card_hit("C-771", "钻矿观察站位要求精确落格，不接受一格半径内停步")
        try:
            after = yield from move_local(ex, state, next_stance["pos"], rng=0, require_move=True, retries=0)
        except LocalMoveMiss:
            after = None
        # An unsafe landing or a session change must stop the approach, not switch stances.
        status = _safe_status(ex, state, dimension)
        actual = block_cell(status["pos"])
        if not outside_cave(actual):
            raise DiamondStanceUnconfirmed("钻矿近接意外停在天然洞腔边缘")
        if actual == stand:
            if after is None or block_cell(after["pos"]) != stand:
                card_hit("C-777", "以最新安全状态确认已进入钻矿观察站位")
            return status
        # _safe_status already checked the actual cell's support and clearance.
        if _in_reach(ex, status, target, reach=4) and _safe_excavation(ex, actual, (target,), protected):
            card_hit("C-777", "未落入目标格，但实际落点可安全采掘钻矿")
            return status
        missed_stance = True
    if missed_stance:
        card_hit("C-777", "已试尽钻矿观察站位，交回上层换矿或退避")
    return None


def approach_below_tread(ex, state, target: Cell, origin: Cell, *, protected, known_air, check, landed):
    """Take at most three observed dry steps; never cut a tread to reach the face."""
    def neighbors(cell):
        x, y, z = cell
        return ((x + dx, y + dy, z + dz) for dy in (0, -1) for dx, dz in CARDINALS)

    def dry_step(source, cell, *, force=False):
        return (_standing(ex, cell, force=force)
                and (cell[1] == source[1]
                     or _dry_name(mining_block(ex, _above(cell, 2), force=force)) in _PATCH_AIR)
                and not cave_tread(ex, cell, known_air))

    def exposes(cell, route):
        return (_in_reach(ex, {"pos": foot_center(cell)}, target, reach=DIG_EYE_REACH)
                and _safe_excavation(ex, cell, (target,), [*protected, *route[1:-1]]))

    frontier = [(origin,)]
    seen = {origin}
    route = None
    for _ in range(3):
        following = []
        for prefix in frontier:
            for cell in neighbors(prefix[-1]):
                if cell in seen or not dry_step(prefix[-1], cell):
                    continue
                seen.add(cell)
                candidate = (*prefix, cell)
                if exposes(cell, candidate):
                    route = candidate[1:]
                    break
                following.append(candidate)
            if route is not None:
                break
        if route is not None:
            break
        frontier = following
    if route is None:
        return None

    source = origin
    for cell in route:
        def check_start(status):
            check(status, source)
            if not dry_step(source, cell, force=True):
                raise DiamondStanceUnconfirmed("绕开踏步前未确认邻阶仍然干燥可走")

        yield from move_local(ex, state, foot_center(cell), rng=0, max_distance=2, retries=0,
                              stop_on=("hurt", "death"), check_start=check_start)
        status = _safe_status(ex, state, "overworld", force=True)
        check(status, cell)
        landed(status["pos"])
        source = cell
    if not (_in_reach(ex, status, target, reach=DIG_EYE_REACH)
            and _safe_excavation(ex, source, (target,), protected)):
        raise DiamondStanceUnconfirmed("绕开踏步后矿面未通过视线与承重复核")
    return status
