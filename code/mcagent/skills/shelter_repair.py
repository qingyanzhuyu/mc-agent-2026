"""Fresh geometry and bounded dry routes for Tier 1 construction."""
from __future__ import annotations

from dataclasses import dataclass
import math
from functools import partial
from itertools import product

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .camp_plan import is_protected_cell
from .items import AIR, NAV_FAIL_CODES, PASSABLE_COVER, bare, is_safe_solid_floor
from .mining import matches_fluid
from .nav import overlaps_player_aabb
from .observations import observe_block
from .reach import settle_dry_landing
from .shelter_site import (
    Cell, MAX_PAD_CELLS, MAX_TOTAL_EDITS, _EXIT_SUPPORT, is_clearable_cover,
    shelter_door_open, shelter_exit_cell_is_dry,
)
from .sightline import STATION_EYE_REACH, block_cell, can_see_block, cardinal_neighbors, eye_pos, eye_to_block_dist, feet_pos
from .voxel_cache import get_cached_blocks

BLAST_BLOCKS = ("cobblestone", "cobbled_deepslate", "stone_bricks", "blackstone")
APPROACH_RADIUS = 5
MAX_FAILED_STANDS = 3
MOVE_FAILURES = frozenset(NAV_FAIL_CODES) | {"timeout", "read_timeout"}
STOP_ON = ("hurt", "death")
_DRY_AIR = AIR - {"void_air"}


class ShelterWorkBlocked(Replan):
    """No safe progress from the current approach."""


def check_receipt(receipt):
    if receipt.get("dimension_changed"):
        raise Replan("避难所施工期间切换维度") from ApiError("dimension_changed", extra=receipt)
    if cause := receipt.get("interrupted_by"):
        raise Replan(f"避难所施工中断：{cause}") from ApiError("interrupted", str(cause), {"cause": cause})


def local_failure(exc, codes):
    code, detail = failure(exc)
    return (code in codes and "抢占" not in str(exc) and not detail.get("dimension_changed")
            and not detail.get("interrupted_by") and detail.get("cause") not in STOP_ON)


def dry_grounded(st):
    return (st.get("ready") is not False and st.get("alive") is not False and st.get("on_ground") is True
            and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire")))


def observe_landing(ex, state, check, *, settle):
    st = state.refresh_status(ex.client, max_age_s=0)
    check(st)
    if settle and st.get("pos") and st.get("on_ground") is not True and not (st.get("in_water") or st.get("submerged")):
        card_hit("C-245", "干地未落稳，先短轮询复核再决定施工或挂起")
        st = settle_dry_landing(ex, state, delays=(0.12, 0.16, 0.27))
        check(st)
    return st


def dry_block(block):
    name = bare(block.get("name"))
    return bool(name and name not in {"void_air", "seagrass", "tall_seagrass", "kelp", "kelp_plant"}
                and not matches_fluid(block))


def confirmed_shell_block(block):
    return bare(block.get("name")) in BLAST_BLOCKS and dry_block(block)


def clearable_gap(block):
    name = bare(block.get("name"))
    return dry_block(block) and (name in _DRY_AIR or (block.get("diggable") is not False and is_clearable_cover(name)))


def floor_is_dry(block):
    return bare(block.get("name")) in _EXIT_SUPPORT and dry_block(block)


def stand_is_dry(read, cell):
    def known_dry(pos):
        block = read(pos)
        return block if dry_block(block) else {}

    return shelter_exit_cell_is_dry(known_dry, cell)


def stand_position(cell):
    x, y, z = cell
    return x + 0.5, float(y), z + 0.5


def approach_radius(a, b):
    return max(abs(a[0] - b[0]), abs(a[2] - b[2]))


def shell_order(bp):
    cx, _, cz = bp["center"]

    def outside_first(c):
        return -abs(c[0] - cx) - abs(c[2] - cz)

    door_x, _, door_z = bp["door_cells"][0]
    entrance = math.atan2(door_z - cz, door_x - cx)

    def roof_key(cell):
        if approach_radius(bp["center"], cell) != 2:
            return (1, outside_first(cell))
        # One circuit from the apron; place the block over the doorway last on
        # the rim so its neighboring roof blocks can support it.
        angle = (math.atan2(cell[2] - cz, cell[0] - cx) - entrance) % math.tau
        return (0, angle or math.tau)

    return (*sorted(bp["wall_cells"], key=lambda c: (c[1], outside_first(c))),
            *sorted(bp["roof_cells"], key=roof_key))


@dataclass
class ShellInspection:
    confirmed: set[Cell]
    gaps: tuple[Cell, ...]
    obstructed_gaps: tuple[Cell, ...]
    floor: dict[Cell, dict]
    airspace: dict[Cell, dict]

    def details(self):
        return {
            "confirmed": len(self.confirmed),
            "gaps": [list(cell) for cell in self.gaps],
            "obstructed_gaps": [list(cell) for cell in self.obstructed_gaps],
            **{kind: [{"pos": list(cell), "block": bare(block.get("name")) or "unknown"}
                      for cell, block in issues.items()]
               for kind, issues in (("floor", self.floor), ("airspace", self.airspace))},
        }


def _airspace_issue(block):
    name = bare(block.get("name"))
    # Dry fixtures (including installed doors) are not clearance targets.
    return not dry_block(block) or (
        name not in AIR and (is_clearable_cover(name) or not is_safe_solid_floor(block))
    )


def observe_shell(ex, bp):
    cx, cy, cz = bp["center"]
    shell = shell_order(bp)
    floor = [(cx + dx, cy - 1, cz + dz) for dx, dz in product(range(-2, 3), repeat=2)]
    airspace = [(cx + dx, cy + dy, cz + dz) for dx, dy, dz in product(range(-1, 2), range(2), range(-1, 2))]
    blocks = get_cached_blocks(ex, (*shell, *floor, *airspace, *bp["door_cells"]), force=True)
    confirmed = {cell for cell in shell if confirmed_shell_block(blocks.get(cell, {}))}
    gaps = tuple(cell for cell in shell if cell not in confirmed)
    return ShellInspection(
        confirmed, gaps, tuple(cell for cell in gaps if not clearable_gap(blocks.get(cell, {}))),
        {cell: block for cell in floor if not floor_is_dry(block := blocks.get(cell, {}))},
        {cell: block for cell in (*airspace, *bp["door_cells"]) if _airspace_issue(block := blocks.get(cell, {}))},
    )


def pad_support(cell):
    x, y, z = cell
    return x, y - 1, z


def repairable_terrain_cell(cell, block):
    return (clearable_gap(block) and bare(block.get("name")) != "sweet_berry_bush"
            and not is_protected_cell(cell))


def can_repair_shell_terrain(ex, inspection):
    """Only clear dry cover or fill one-block recesses on observed dry support."""
    floor, airspace = inspection.floor, inspection.airspace
    if (len(floor) > MAX_PAD_CELLS or len(floor) + len(airspace) > MAX_TOTAL_EDITS
            or any(not repairable_terrain_cell(cell, block)
                   for cells in (floor, airspace) for cell, block in cells.items())):
        return False
    supports = tuple(map(pad_support, floor))
    blocks = get_cached_blocks(ex, supports, force=True) if supports else {}
    return all(floor_is_dry(blocks.get(cell, {})) for cell in supports)


def repair_target(ex, source, cell, *, blocks=None):
    if overlaps_player_aabb(feet_pos(source), cell) or eye_to_block_dist(source, cell) > STATION_EYE_REACH:
        return None
    if blocks is None:
        blocks = {}
    eye = block_cell(eye_pos(source))
    bounds = [range(min(a, b), max(a, b) + 1) for a, b in zip(eye, cell)]
    unread = [pos for pos in product(*bounds) if pos not in blocks]
    if unread:
        found = get_cached_blocks(ex, unread, force=True)
        blocks.update((pos, found.get(pos, {})) for pos in unread)
    target = blocks[cell]
    if dry_block(target) and can_see_block(ex, source, cell, passable=_DRY_AIR | PASSABLE_COVER,
                                         reject_waterlogged=True, cache=blocks):
        return target
    return None


def _columns(ex, cells):
    blocks = get_cached_blocks(ex, [(x, y + dy, z) for x, y, z in cells for dy in (-1, 0, 1)], force=True)
    return lambda p: blocks.get(p, {})


def route_signature(ex, cells):
    read = _columns(ex, cells)
    result = []
    for x, y, z in cells:
        cell = (x, y, z)
        if not all(bare(read((x, y + dy, z)).get("name")) for dy in (-1, 0, 1)):
            result.append(None)
        elif (door := bare(read(cell).get("name"))).endswith("_door"):
            result.append((shelter_door_open(read, cell, door), floor_is_dry(read((x, y - 1, z)))))
        else:
            result.append(stand_is_dry(read, cell))
    return tuple(result)


class RepairMoves:
    def __init__(self, ex, state, bp, check):
        self.ex, self.state, self.bp, self.check = ex, state, bp, check
        self.read = partial(observe_block, ex, force=True)
        self.failed = set()
        self.watched = set()
        self._shore_attempted = False

    def status(self, *, settle=False):
        return observe_landing(self.ex, self.state, self.check, settle=settle)

    def _move_to(self, stand, *, timeout, reason):
        dest = list(stand_position(stand))
        try:
            result = self.ex.move_to(pos=dest, rng=0, timeout=timeout, retries=0, stop_on=STOP_ON)
        except (ApiError, Replan) as exc:
            if not local_failure(exc, MOVE_FAILURES):
                raise
            yield rec("shelter_approach_blocked", pos=dest, reason=reason, error_code=failure(exc)[0])
        else:
            yield rec("move_to", result, pos=dest, reason=reason)
            check_receipt(result)

    def _shore(self, st):
        self._shore_attempted = True
        cur = st["pos"]
        found = self.ex.client.find_blocks(types=sorted(_EXIT_SUPPORT), radius=8, limit=64)
        cells = set()
        for block in found.get("blocks") or ():
            if floor_is_dry(block) and block.get("pos"):
                x, y, z = block_cell(block["pos"])
                stand = (x, y + 1, z)
                if 0 <= stand[1] - cur[1] <= 6 and math.dist(cur, stand_position(stand)) <= 8:
                    cells.add(stand)
        read = _columns(self.ex, cells)
        stand = next((c for c in sorted(cells, key=lambda c: (math.dist(cur, stand_position(c)), c))
                      if stand_is_dry(read, c)), None)
        before = self.status()
        if (stand is not None and before.get("pos") and (before.get("in_water") or before.get("submerged"))
                and 0 <= stand[1] - before["pos"][1] <= 6 and math.dist(before["pos"], stand_position(stand)) <= 8):
            self.watched.add(stand)
            card_hit("C-245", "涉水后仅尝试一次已验干燥岸位")
            yield from self._move_to(stand, timeout=5.0, reason="shelter_dry_shore")
        return self.status(settle=True)

    def ground(self, *, settle=True, shore=True):
        st = self.status(settle=settle)
        if shore and not self._shore_attempted and st.get("pos") and (st.get("in_water") or st.get("submerged")):
            st = yield from self._shore(st)
        if st.get("pos"):
            stand = block_cell(st["pos"])
            if dry_grounded(st) and stand_is_dry(_columns(self.ex, (stand,)), stand):
                return st
            self.watched.add(stand)
        raise ShelterWorkBlocked("no_safe_landing")

    def routes(self, start):
        """Dry same-height routes rooted at a verified stance; reserve unfinished walls."""
        center = self.bp["center"]
        if start[1] != center[1] or approach_radius(center, start) > APPROACH_RADIUS:
            return {}
        paths = {start: ()}
        seen = {start} | self.failed | set(self.bp["wall_cells"])
        frontier = [start]
        while frontier:
            parents = {}
            for here in frontier:
                for cell in cardinal_neighbors(here):
                    if cell not in seen and approach_radius(center, cell) <= APPROACH_RADIUS:
                        seen.add(cell)
                        parents[cell] = here
            if not parents:
                break
            read = _columns(self.ex, parents)
            frontier = []
            for cell, parent in parents.items():
                if stand_is_dry(read, cell):
                    paths[cell] = (*paths[parent], cell)
                    frontier.append(cell)
                else:
                    self.watched.add(cell)
        return paths

    def repair_path(self, paths, target, tried=(), *, outside=None):
        blocks = {}
        center = self.bp["center"]
        for side in (False, True) if outside is None else (outside,):
            for stand, path in paths.items():
                if path and stand not in tried and (approach_radius(center, stand) > 2) == side:
                    if repair_target(self.ex, stand_position(stand), target, blocks=blocks) is not None:
                        return path
        return None

    def _move(self, origin, stand, *, remote=False):
        self.watched.add(stand)
        before = self.status(settle=True)
        read = _columns(self.ex, (origin, stand))
        if (not before.get("pos") or block_cell(before["pos"]) != origin or not dry_grounded(before)
                or not stand_is_dry(read, origin) or not stand_is_dry(read, stand)):
            self.failed.add(stand)
            if not dry_grounded(before):
                yield from self.ground(settle=False)
            return None
        yield from self._move_to(stand, timeout=5.0 if remote else 2.0,
                                 reason="shelter_work_return" if remote else "shelter_resume")
        after = yield from self.ground()
        if block_cell(after["pos"]) == stand and math.dist(after["pos"], stand_position(stand)) <= 0.25:
            return after
        self.failed.add(stand)
        self.watched.add(block_cell(after["pos"]))
        return None

    def return_to_stand(self, st, stand):
        origin = block_cell(st["pos"])
        # Include intervening columns in evidence used to wake a blocked approach.
        steps = max(1, approach_radius(origin, stand))
        for i in range(steps + 1):
            cell = block_cell(tuple(a + (b - a) * i / steps for a, b in zip(origin, stand)))
            self.watched.add(cell)
            self.watched.update(cardinal_neighbors(cell))
        return (yield from self._move(origin, stand, remote=True))

    def walk(self, st, path):
        for stand in path:
            here = block_cell(st["pos"])
            if len(self.failed) >= MAX_FAILED_STANDS or stand in self.failed or stand not in cardinal_neighbors(here):
                return None
            st = yield from self._move(here, stand)
            if st is None:
                return None
        return st
