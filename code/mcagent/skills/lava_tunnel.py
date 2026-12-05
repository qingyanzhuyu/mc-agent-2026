"""Bounded, dry one-column steps to underground lava; never use landmark navigation."""
from __future__ import annotations

from itertools import islice
from time import monotonic

from ..cardhit import card_hit
from ..runtime import Replan
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .field import settle_local_status
from .items import AIR, NAV_FAIL_CODES, PASSABLE_COVER, SOLID_SUPPORT, STONE_OR_BETTER_PICKS, bare, lowest_usable_pick
from .mining import CARDINALS, _thin_snow, matches_fluid
from .mining_terrain import MINING_PROBE_MAX_AGE_S, mining_block, mining_blocks
from .night_shelter import is_night_shelter_window, safe_for_night_work
from .sightline import block_cell, can_reach_block
from .surface_return import is_underground
from .terrain_scan import OCCLUDED
from .voxel_cache import track_local_mutation
from .world_memo import is_lava_bucket_source, memo_for

LAVA_SCAN_RADIUS = 27  # Spherical scan contains the horizontal 24 / vertical 10 envelope.
_HORIZONTAL_REACH = 24
_VERTICAL_REACH = 10
_MAX_DIGS = 24
_MAX_MOVES = 40
_MAX_SECONDS = 60.0
_STOP_ON = ("hurt", "death")
_SUPPORT = SOLID_SUPPORT | {"bedrock", "obsidian", "blackstone"}
_AIR = AIR - {"void_air"}
_UNSTABLE = {"void_air", "powder_snow", "pointed_dripstone", "unknown", OCCLUDED}
_ROUTE_ERRORS = frozenset(NAV_FAIL_CODES) | {"dig_unconfirmed", "out_of_reach", "protected_region", "timeout", "read_timeout"}


def _height(cell, dy):
    x, y, z = cell
    return x, y + dy, z


def _horizontal_sq(a, b):
    return (a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2


def lava_tunnel_range(origin, source):
    return (_horizontal_sq(origin, source) <= _HORIZONTAL_REACH ** 2
            and abs(origin[1] - source[1]) <= _VERTICAL_REACH)


def _dry(block):
    name = bare(block.get("name"))
    info = BLOCK_TABLE.get(name)
    return (bool(name) and name not in _UNSTABLE and not matches_fluid(block)
            and not (info and (info.falling or info.danger or info.fluid)))


def _solid(block):
    return bare(block.get("name")) in _SUPPORT and _dry(block)


def _passable_cover(block, name):
    return (name in PASSABLE_COVER or (name == "snow" and _thin_snow(block))) and _dry(block)


def _clear_sweep(block):
    name = bare(block.get("name"))
    return name in _AIR or _passable_cover(block, name)


def lava_underground(state, ex):
    if is_underground(state):
        return True
    status = state.st
    pos = status.get("pos")
    if not pos or pos[1] >= 40 or bare(status.get("dimension") or "overworld") != "overworld":
        return False
    foot = block_cell(pos)
    roof = mining_blocks(ex, (_height(foot, dy) for dy in range(1, 9)), need_props=False,
                         max_age_s=MINING_PROBE_MAX_AGE_S)
    return any((info := BLOCK_TABLE.get(bare(block.get("name")))) is not None
               and info.collision == "block" and not info.transparent and not info.fluid
               for block in roof.values())


def underground_lava_sources(ex, state, status, observed, *, allow_cauldron=False):
    """Merge the live scan with resource entries; a surface landmark alone is not evidence."""
    origin = block_cell(status["pos"])
    dim = status["dimension"]
    memo = memo_for(state)
    if memo.has_landmark("surface_lava", dimension=dim):
        card_hit("C-991", "天然洞穴按地下处理不走地表导航")

    entries = (pos for pos in memo.lava_candidates(dimension=dim, origin=status, include_landmarks=False)
               if lava_tunnel_range(origin, pos))
    visible = sorted((p for p in observed if lava_tunnel_range(origin, p)),
                     key=lambda p: (_horizontal_sq(origin, p) + (p[1] - origin[1]) ** 2, p))
    for pos in dict.fromkeys((*islice(entries, 16), *visible)):
        if memo.lava_cooling(pos, dimension=dim):
            continue
        fresh = mining_block(ex, pos, force=True)
        name = bare(fresh.get("name"))
        if (name == "lava" or allow_cauldron) and is_lava_bucket_source(name, fresh.get("properties")):
            memo.observe_lava(pos, fresh, dimension=dim, fresh=True)
            yield pos


class LavaTunnelMiss(Replan):
    """Local access failed; do not invalidate a source recorded in the world memo."""


def _column(ex, here, step, *, force):
    """Top-down cuts, or None if opening the column could release fluid or debris."""
    x, y, z = step
    highest = max(y, here[1]) + 1
    body = tuple((x, cy, z) for cy in range(highest, y - 1, -1))
    floor = (x, y - 1, z)
    shell = {(x, highest + 1, z), *((x + dx, cy, z + dz) for _, cy, _ in body for dx, dz in CARDINALS)}
    sweep = (_height(here, 2),) if y > here[1] else ()
    blocks = mining_blocks(ex, (*body, floor, *shell, *sweep), force=force,
                           max_age_s=MINING_PROBE_MAX_AGE_S)
    if (not _solid(blocks.get(floor, {})) or any(not _dry(blocks.get(p, {})) for p in shell)
            or any(not _clear_sweep(blocks.get(p, {})) for p in sweep)):
        return None
    cuts = []
    for p in body:
        block = blocks.get(p, {})
        name = bare(block.get("name"))
        # Keep the actual head cell consistent with _standing; lower cover
        # and cover in the extra clearance of a descending step need no cut.
        if name in _AIR or (p[1] != y + 1 and _passable_cover(block, name)):
            continue
        if name not in SOLID_SUPPORT or not _dry(block) or block.get("diggable") is False:
            return None
        cuts.append(p)
    return cuts


class LavaTunnel:
    """One shared route budget per skill attempt, including unsuccessful branches."""

    def __init__(self, ex, state, status):
        self.ex, self.state = ex, state
        self.dimension, self.health = status["dimension"], status.get("health", 20)
        self.scope, self.epoch = state.world_scope(), ex._preempt_epoch
        self.deadline = monotonic() + _MAX_SECONDS
        self.digs = self.moves = 0
        self.dig_limit, self.move_limit = _MAX_DIGS, _MAX_MOVES
        self.vertical_reach = _VERTICAL_REACH

    @classmethod
    def for_descent(cls, ex, state, status, *, depth_limit):
        """Allow a longer staircase without relaxing dry-footing checks or the deadline."""
        tunnel = cls(ex, state, status)
        extra = max(0, depth_limit - _VERTICAL_REACH)
        tunnel.dig_limit += 4 * extra
        tunnel.move_limit += extra
        tunnel.vertical_reach += extra
        return tunnel

    def _remaining(self):
        left = self.deadline - monotonic()
        if left <= 0:
            raise LavaTunnelMiss("地下岩浆巷道达到 60 秒预算")
        return left

    def _standing(self, here, *, status=None):
        ex, state = self.ex, self.state
        if status is None:
            status = state.refresh_status(ex.client, max_age_s=0)
        if (ex._preempt_epoch != self.epoch or state.world_scope() != self.scope
                or (state.safety_intent or {}).get("severity") == "urgent" or state.get_recent_hurt()
                or status.get("dimension") != self.dimension or status.get("health", 20) < self.health
                or status.get("ready") is not True or status.get("alive") is False or not status.get("pos")
                or status.get("on_ground") is not True or any(status.get(flag) for flag in
                    ("in_lava", "in_water", "submerged", "on_fire", "in_vehicle"))
                or (is_night_shelter_window(status) and not safe_for_night_work(state, status, clear_dist=8.0,
                                                                            client=ex.client))):
            raise Replan("地下岩浆作业站位或安全状态变化，停止开凿")
        if block_cell(status["pos"]) != here:
            raise LavaTunnelMiss("地下岩浆巷道未到达预定脚格")
        floor, head = _height(here, -1), _height(here, 1)
        blocks = mining_blocks(ex, (floor, here, head), force=True)
        feet = blocks.get(here, {})
        name = bare(feet.get("name"))
        if (not _solid(blocks.get(floor, {})) or bare(blocks.get(head, {}).get("name")) not in _AIR
                or (name not in _AIR and not _passable_cover(feet, name))):
            raise LavaTunnelMiss("地下岩浆作业未确认干燥承重和净空")
        if name not in _AIR:
            card_hit("C-1131", "浅层岩浆巷道确认实底和头部净空，允许干燥地被脚格")
        return status

    def _step(self, here, step, source, *, retreat=False, low_source=False):
        ex, state = self.ex, self.state
        while True:
            self._remaining()
            status = self._standing(here)
            cuts = _column(ex, here, step, force=True)
            if cuts is None or len(cuts) > (0 if retreat else self.dig_limit - self.digs):
                return False
            if not cuts:
                break
            pos = cuts[0]
            if state.inventory_dirty:
                state.refresh_inventory(ex.client)
            if not any(state.count(pick) for pick in STONE_OR_BETTER_PICKS) or not can_reach_block(
                ex, status, pos, reject_waterlogged=True,
                read_block=lambda p: mining_block(ex, p, force=True),
            ):
                return False
            self._remaining()
            self.digs += 1
            try:
                with track_local_mutation(ex, state, pos, dimension=self.dimension):
                    tool, _ = lowest_usable_pick(state.inventory, STONE_OR_BETTER_PICKS)
                    if tool in ("stone_pickaxe", "copper_pickaxe", "iron_pickaxe"):
                        card_hit("C-1627", f"岩浆巷道显式用 {tool}，避免网关自动换钻镐")
                    else:
                        tool = None
                    receipt = ex.dig(list(pos), collect=False, tool=tool, retries=0, stop_on=_STOP_ON)
            except Replan as err:
                code, detail = failure(err)
                if (ex._preempt_epoch != self.epoch or "抢占" in str(err)
                        or detail.get("interrupted_by") or detail.get("dimension_changed") or detail.get("cause") == "stop"
                        or (code != "nothing_to_dig" and code not in _ROUTE_ERRORS)):
                    raise
                yield rec("lava_tunnel", pos=pos, source=source, error_code=code)
                self._standing(here)
                if code == "nothing_to_dig" and bare(mining_block(ex, pos, force=True).get("name")) in _AIR:
                    card_hit("C-1349", "巷道挖掘报 nothing_to_dig，鲜读为空气后继续复核巷道")
                    continue
                return False
            card_hit("C-991", "地下岩浆挖短巷道接近")
            yield rec("lava_tunnel", receipt, pos=pos, source=source, landing=step)
            if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                raise Replan("地下岩浆挖掘被打断或切换维度")
            if receipt.get("warning") or bare(mining_block(ex, pos, force=True).get("name")) not in _AIR:
                return False

        if self.moves >= self.move_limit:
            raise LavaTunnelMiss("地下岩浆巷道达到移动预算")
        x, y, z = step
        self.moves += 1
        try:
            receipt = ex.move_to(pos=[x + 0.5, y, z + 0.5], rng=0, timeout=min(3.0, self._remaining()),
                                 retries=0, stop_on=_STOP_ON)
        except Replan as err:
            code, _ = failure(err)
            if code not in _ROUTE_ERRORS or "抢占" in str(err):
                raise
            yield rec("move_to", pos=step, error_code=code)
            raise LavaTunnelMiss("地下岩浆巷道挪步未确认") from err
        yield rec("move_to", receipt, pos=step)
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("地下岩浆巷道移动被打断或切换维度")
        status = settle_local_status(ex, state)
        if status.get("pos") and block_cell(status["pos"]) == here:
            self._standing(here, status=status)
            return False
        self._standing(step, status=status)
        if low_source and step[1] < here[1]:
            card_hit("C-991", "地下低处岩浆挖台阶到同高站位")
        return True

    def _retreat(self, here, source, previous):
        if previous is not None:
            return _column(self.ex, here, previous, force=True) == []
        x, y, z = here
        return any(_column(self.ex, here, (x + dx, ny, z + dz), force=True) == []
                   for dx, dz in CARDINALS if (x - source[0]) * dx + (z - source[2]) * dz > 0
                   for ny in (y, y + 1, y - 1))

    def approach(self, source, at_site, *, require_retreat=True):
        """Try verified adjacent cells in goal order; backtrack on dry known steps only."""
        start = block_cell(self.state.st["pos"])
        if (_horizontal_sq(start, source) > _HORIZONTAL_REACH ** 2
                or abs(start[1] - source[1]) > self.vertical_reach):
            return None
        level = source[1]
        # A bank already one block above the source is a valid work level; don't cut its floor.
        target_y = level + int(start[1] == level + 1)
        low_source = start[1] - level >= 3
        trail = [start]
        visited = {start}
        tried = set()
        while trail:
            self._remaining()
            here = trail[-1]
            status = self._standing(here)
            if 1 <= _horizontal_sq(here, source) <= 4 and level <= here[1] <= level + 1:
                if not require_retreat or self._retreat(here, source, trail[-2] if len(trail) > 1 else None):
                    if (evidence := at_site(status, source)) is not None:
                        self._remaining()
                        return status, evidence
            x, y, z = here
            dy = (target_y > y) - (target_y < y)
            heights = (y + dy, y) if dy else (y, y - 1, y + 1)
            # A deep spiral may reuse an XZ column below an earlier tread,
            # but the next step's head cut must not touch its supporting block.
            active_columns = {(px, pz) for px, py, pz in trail
                              if self.vertical_reach == _VERTICAL_REACH or abs(py - y) <= 4}
            steps = [(x + dx, ny, z + dz) for dx, dz in CARDINALS for ny in heights
                     if (x + dx, z + dz) not in active_columns]
            steps.sort(key=lambda p: (_horizontal_sq(p, source), abs(p[1] - target_y)))
            for step in steps:
                self._remaining()
                if (step in visited or (here, step) in tried or step[::2] == source[::2]
                        or _horizontal_sq(start, step) > _HORIZONTAL_REACH ** 2):
                    continue
                tried.add((here, step))
                cuts = _column(self.ex, here, step, force=False)
                if cuts is None or len(cuts) > self.dig_limit - self.digs:
                    continue
                if (yield from self._step(here, step, source, low_source=low_source)):
                    visited.add(step)
                    trail.append(step)
                    break
            else:
                trail.pop()
                if trail and not (yield from self._step(here, trail[-1], source, retreat=True)):
                    raise LavaTunnelMiss("地下岩浆巷道退路已变化")
        return None
