"""C-1259: read-only exposed-ore radar for one MineDiamond run.

Official API v1.3.27 §§3.3, 3.4.1 supply ore identities; a masked cell is
opaque geometry only. Cave anchors and adjacency are survey hints, not
walkable cells, proof of a natural cave, or permission to dig toward it.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from math import dist, hypot, isfinite
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .items import OPEN_AIR, bare
from .mining import MINE_FLUIDS
from .sightline import Cell, Point3, block_cell, block_center, face_neighbors, feet_pos
from .terrain_view import _decode, _index, _section
from .world_memo import CATEGORY_BLOCKS, ledger_dimension, memo_for

_RADIUS = 128
_SCAN_SPACING = 24.0
_SHALLOW_ORES_ABOVE_Y = 18  # C-1504: shallow descent only needs diamond guidance.
_LAVA_SCAN_SPACING = 32.0
GUIDANCE_RADIUS = 64
ORE_LAVA_RADIUS = 16
LAVA_TYPES = ("lava",)  # The block ID is lava even when its level is nonzero (§3.3).
_FIND_LIMIT = 128
_SECTION_BUDGET = 3  # Stance section plus up to two relevant hit/neighbor sections.
_NEAR_HIT_RADIUS = 24
_DIAMONDS = CATEGORY_BLOCKS["diamond_ore"]
_OTHER_ORES = {
    name: category
    for category in ("iron_ore", "gold_ore", "redstone_ore", "lapis_ore")
    for name in CATEGORY_BLOCKS[category]
    if name != "nether_gold_ore"
}
_ORES = dict.fromkeys(_DIAMONDS, "diamond_ore") | _OTHER_ORES
_OPENINGS = OPEN_AIR | MINE_FLUIDS
_NO_GEOMETRY = {None, "", "unknown", "void_air"}
_ANCHOR_LANDMARKS = ("cave", "ravine", "lush_caves", "dripstone_caves", "lava_source", "lava")
_Section = list[str | None]
_Hit = tuple[Cell, str, float]


def nearest_layer_ore(origin: Cell, ores: Iterable[Cell], *, dy: int = 4, radius: float = 64.0) -> Cell | None:
    """Pick the closest recorded diamond level enough for a 1x2 tunnel; no new probes."""
    best = None
    for ore in ores:
        if abs(ore[1] - origin[1]) > dy:
            continue
        distance = dist(origin, block_center(ore))
        if distance > radius:
            continue
        rank = (distance, ore)
        if best is None or rank < best[0]:
            best = (rank, ore)
    return best[1] if best is not None else None


def _stance(status: Mapping) -> Point3 | None:
    if any(status.get(key) is False for key in ("ready", "alive", "on_ground")):
        return None
    try:
        pos = feet_pos(status)
    except Replan:
        return None
    return pos if pos[1] <= 40 else None


def _find_hits(result: Mapping, types: tuple[str, ...], origin: Point3, *, limit=_FIND_LIMIT) -> Iterator[_Hit]:
    rows = result.get("blocks")
    if not isinstance(rows, list):
        return
    for row in rows[:limit]:
        if not isinstance(row, Mapping) or (name := bare(row.get("name"))) not in types:
            continue
        pos = row.get("pos")
        if not isinstance(pos, (tuple, list)) or len(pos) != 3 or any(type(v) is not int for v in pos):
            continue
        cell = tuple(pos)
        yield cell, name, dist(origin, block_center(cell))


def _cell_at(section: Cell, index: int) -> Cell:
    x, y, z = section
    return ((x << 4) + (index & 15), (y << 4) + (index >> 8), (z << 4) + ((index >> 4) & 15))


def _cave_adjacency(cell: Cell, sections: Mapping[Cell, _Section | None]) -> bool | None:
    unknown = False
    for face in face_neighbors(cell):
        names = sections.get(_section(face))
        name = names[_index(face)] if names is not None else None
        if name in _OPENINGS:
            return True
        unknown |= name in _NO_GEOMETRY
    return None if unknown else False


def _cave_anchor(section: Cell, names: _Section, origin: Point3) -> Cell | None:
    best = None
    for i, name in enumerate(names):
        if name == "air":
            # Ignore ordinary one-wide mine passages; require a visible 2×2 pocket.
            if (i & 15 == 15 or (i >> 4) & 15 == 15 or names[i + 1] not in OPEN_AIR
                    or names[i + 16] not in OPEN_AIR or names[i + 17] not in OPEN_AIR):
                continue
        elif name != "cave_air" and name not in MINE_FLUIDS:
            continue
        cell = _cell_at(section, i)
        if cell[1] <= 40:
            rank = (dist(origin, block_center(cell)), cell)
            if best is None or rank < best:
                best = rank
    return best[1] if best is not None else None


class OreRadar:
    """Per-run scan cadence and cave hints. No movement, digs, or point probes."""

    def __init__(self) -> None:
        self._last_scan: Point3 | None = None
        self._scanned_deep = False
        self._lava_scan: tuple[Point3, float, tuple[Cell, ...]] | None = None
        self._sections_unsupported = False
        self._section_retry_at = 0.0
        self._anchors: dict[Cell, Cell] = {}

    def _read_section(self, client, section: Cell, origin: Point3) -> _Section | None:
        if self._sections_unsupported or monotonic() < self._section_retry_at or not -4 <= section[1] < 20:
            return None
        getter = getattr(client, "get_section", None)
        if getter is None:
            self._sections_unsupported = True
            return None
        try:
            names = _decode(section, getter(section=section))
        except ApiError as err:
            if err.code == "unsupported_api":
                self._sections_unsupported = True
            elif err.code == "rate_limited":
                ms = err.extra.get("retry_after_ms")
                delay = max(0.001, ms / 1000) if type(ms) in (int, float) and isfinite(ms) else 1.0
                self._section_retry_at = monotonic() + delay
            elif err.code not in ("not_loaded", "out_of_range"):
                raise
            return None
        if names is not None:
            self._anchors.pop(section, None)
            if (anchor := _cave_anchor(section, names, origin)) is not None:
                self._anchors[section] = anchor
                if len(self._anchors) > 64:
                    del self._anchors[next(iter(self._anchors))]
        return names

    def scan(self, ex, state, status: Mapping) -> None:
        """Scan at the first mine stance, first y≤16 stance, and every 24 blocks thereafter."""
        if (origin := _stance(status)) is None or ledger_dimension(state, status.get("dimension")) != "overworld":
            return
        deep = origin[1] <= 16
        if (self._last_scan is not None and (self._scanned_deep or not deep)
                and dist(origin, self._last_scan) < _SCAN_SPACING):
            card_hit("C-1504", "探钻 128m 扫描步进放大到 24m，位移不足不再重复双扫")
            return
        self._last_scan = origin
        self._scanned_deep |= deep
        card_hit("C-1259", "矿道分层触发 128 格暴露矿扫描，钻石单扫")
        client = ex.client
        hits: dict[Cell, tuple[str, float]] = {}
        if origin[1] > _SHALLOW_ORES_ABOVE_Y:
            # Companion ores can sit far below the descent; their 128 m scan is deferred
            # until the diamond-layer stance already performs a fresh scan (C-1504).
            card_hit("C-1504", "Y>18 浅层下阶只扫 128m 钻石，跳过伴生矿 128m 扫描")
            scans = (_DIAMONDS,)
        else:
            scans = (_DIAMONDS, tuple(_OTHER_ORES))
        for types in scans:
            result = client.find_blocks(types=list(types), radius=_RADIUS, limit=_FIND_LIMIT)
            for cell, name, distance in _find_hits(result, types, origin):
                hits.setdefault(cell, (name, distance))

        current = _section(block_cell(origin))
        sections = {current: self._read_section(client, current, origin)}
        # The typed results are distance-ordered, with diamonds always first.
        for cell, (name, distance) in hits.items():
            if len(sections) >= _SECTION_BUDGET or self._sections_unsupported:
                break
            if name not in _DIAMONDS and distance > _NEAR_HIT_RADIUS:
                continue
            section = _section(cell)
            if section not in sections:
                sections[section] = self._read_section(client, section, origin)
            if sections[section] is None or _cave_adjacency(cell, sections) is not None:
                continue
            # At a section edge, the only observed opening may be across the boundary.
            for face in face_neighbors(cell):
                if len(sections) >= _SECTION_BUDGET:
                    break
                neighbor_section = _section(face)
                if neighbor_section not in sections:
                    sections[neighbor_section] = self._read_section(client, neighbor_section, origin)
        if hits:
            memo = memo_for(state)
            for cell, (name, distance) in hits.items():
                memo.record_exposed_ore(_ORES[name], name, cell, cave_adjacent=_cave_adjacency(cell, sections),
                                        dist=distance)

    def lava_clear(self, ex, status: Mapping, ore: Cell) -> bool:
        """Filter guidance by observed lava; refresh on demand no more than once per 32 blocks."""
        origin = feet_pos(status)
        center = block_center(ore)
        if self._lava_scan is None or dist(origin, self._lava_scan[0]) >= _LAVA_SCAN_SPACING:
            radius = GUIDANCE_RADIUS + ORE_LAVA_RADIUS + int(_LAVA_SCAN_SPACING) + 1
            limit = 500  # The bundled local bridge caps /find_blocks at 500 results.
            result = ex.client.find_blocks(types=LAVA_TYPES, radius=radius, limit=limit)
            rows = result.get("blocks")
            hits = tuple(_find_hits(result, LAVA_TYPES, origin, limit=limit))
            if not isinstance(rows, list) or len(hits) != len(rows):
                return False
            card_hit("C-1504", "露钻候选按需按 32m 步进刷新岩浆覆盖，不再每 12m 白扫")
            card_hit("C-1336", "露钻雷达已用 lava 完成岩浆扫描")
            card_hit("C-1332", "露钻雷达完成不超过网关 500 条上限的岩浆扫描")
            # A capped result only covers the ball inside its last (furthest) hit.
            coverage = radius
            if result.get("total", len(rows)) > len(rows):
                coverage = max((distance for _, _, distance in hits), default=0) - 1
            self._lava_scan = (origin, coverage, tuple(cell for cell, _, _ in hits))
        anchor, coverage, lava = self._lava_scan
        return (dist(anchor, center) + ORE_LAVA_RADIUS < coverage
                and all(dist(ore, cell) > ORE_LAVA_RADIUS for cell in lava))

    def guided_target(self, ex, state, status: Mapping, *, excluded, eligible) -> Cell | None:
        """Pick the nearest eligible exposed-ore cluster by horizontal travel plus drop."""
        origin = _stance(status)
        if origin is None or ledger_dimension(state, status.get("dimension")) != "overworld":
            return None
        x, y, z = block_cell(origin)
        candidates = []
        for entry in memo_for(state).query("diamond_ore", dimension="overworld", origin=origin):
            ore = entry.pos
            if (entry.ore_confirmed_at is None or ore in excluded or ore[1] > y + 1
                    or dist(origin, block_center(ore)) > GUIDANCE_RADIUS or not eligible(entry)):
                continue
            xz = hypot(ore[0] - x, ore[2] - z)
            candidates.append((xz + abs(ore[1] - y), ore))
        return next((ore for _, ore in sorted(candidates) if self.lava_clear(ex, status, ore)), None)

    def cave_anchors(self, state, status: Mapping) -> tuple[Cell, ...]:
        """Return nearby underground survey hints, nearest first and one per section."""
        if (origin := _stance(status)) is None or ledger_dimension(state, status.get("dimension")) != "overworld":
            return ()
        memo = memo_for(state)
        candidates = list(self._anchors.values())
        for kind in ("water", "lava"):
            candidates.extend(entry.pos for entry in memo.query(kind, include_unreachable=True)
                              if entry.block in MINE_FLUIDS)
        for kind in _ANCHOR_LANDMARKS:
            candidates.extend(memo.landmarks(kind))
        ranked: dict[Cell, tuple[float, Cell]] = {}
        for cell in candidates:
            if cell[1] > 40 or (distance := dist(origin, block_center(cell))) > _RADIUS:
                continue
            section, rank = _section(cell), (distance, cell)
            if section not in ranked or rank < ranked[section]:
                ranked[section] = rank
        return tuple(cell for _, cell in sorted(ranked.values())[:16])

    def scan_wall(self, ex, state, status: Mapping, anchor: Cell) -> None:
        """Read the anchor's section; ingest named, exposed ores only (no legacy point fallback)."""
        if (origin := _stance(status)) is None or ledger_dimension(state, status.get("dimension")) != "overworld":
            return
        section = _section(anchor)
        if (names := self._read_section(ex.client, section, origin)) is None:
            return
        card_hit("C-1259", "从矿道侧扫洞壁区块段，只登记已暴露矿")
        memo = memo_for(state)
        sections = {section: names}
        for i, name in enumerate(names):
            if (category := _ORES.get(name)) is not None:
                cell = _cell_at(section, i)
                memo.record_exposed_ore(category, name, cell, cave_adjacent=_cave_adjacency(cell, sections),
                                        dist=dist(origin, block_center(cell)))
