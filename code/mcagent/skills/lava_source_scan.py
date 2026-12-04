"""Local discovery of bucketable lava; callers still verify the worksite and reach."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping

from ..cardhit import card_hit
from .field import scan_blocks
from .items import bare
from .observations import observe_block
from .sightline import Cell, block_cell, cardinal_neighbors, offset_cell
from .voxel_cache import get_cached_blocks, has_batch_get_blocks
from .world_memo import is_lava_bucket_source, memo_for


_CAULDRON = "lava_cauldron"
_LIQUID = frozenset({"lava", "flowing_lava"})
_LEVELS = {str(level): level for level in range(16)}
_MAX_UPSTREAM_STEPS = 3


def _level(block: dict) -> int | None:
    props = block.get("properties")
    if isinstance(props, Mapping):
        level = props.get("level")
        if type(level) is int:
            return level if 0 <= level < 16 else None
        if isinstance(level, str):
            return _LEVELS.get(level)
    return None


def _upstream(seeds, point):
    """BFS from freshly observed flow, expanding each proven cell at its nearest depth."""
    pending = deque((cell, level, 0) for cell, level in seeds.items())
    visited = set(seeds)
    while pending:
        cell, level, depth = pending.popleft()
        falling = level >= 8
        neighbors = (offset_cell(cell, 1),) if falling else cardinal_neighbors(cell)
        for neighbor in neighbors:
            if neighbor in visited:
                continue
            block = point(neighbor)
            name = bare(block.get("name"))
            if name not in _LIQUID or (upstream := _level(block)) is None:
                continue
            # Falling lava is fed from above. Its full-height stream can also
            # feed a horizontal rim; otherwise upstream means a strictly lower level.
            if not falling and level <= upstream < 8:
                continue
            if upstream == 0:
                if name == "lava":
                    visited.add(neighbor)
                    yield neighbor, block
            elif depth + 1 < _MAX_UPSTREAM_STEPS:
                visited.add(neighbor)
                pending.append((neighbor, upstream, depth + 1))


def scan_bucket_sources(ex, state, *, radius: int, limit: int) -> tuple[list[Cell], dict]:
    """Return verified source cells and scan metadata with the original lava candidates.

    Prefer a level-zero search. On a miss, search unfiltered for lava and full
    cauldrons, then trace proven flow up to three face steps if no direct source
    is found. Inferred cells are only in the source list, not in ``scan['blocks']``.
    A change of world, connection or origin cell invalidates the result.
    """
    scope, connection = state.world_scope(), state.connection_epoch
    dim = scope[0]

    def invalid(scan):
        return [], {**scan, "status": "unknown", "blocks": [], "ready": False}

    scan = scan_blocks(ex, state, ("lava",), radius=radius, limit=limit,
                       properties={"level": "0"}, verify=False)
    if scan.get("ready") is False or not scan.get("origin"):
        return invalid(scan)
    origin = block_cell(scan["origin"])

    def active():
        status = state.st
        return (state.world_scope() == scope and state.connection_epoch == connection
                and status.get("ready") is not False and status.get("alive") is not False
                and status.get("pos") and block_cell(status["pos"]) == origin)

    def same_site(result):
        return (active() and result.get("ready") is not False
                and bare(result.get("dimension") or "overworld") == dim
                and result.get("origin") and block_cell(result["origin"]) == origin)

    if not same_site(scan):
        return invalid(scan)
    memo = memo_for(state)

    points: dict[Cell, dict] = {}

    def point(cell):
        if cell not in points:
            if not active() or memo.lava_cooling(cell, dimension=dim):
                return {}
            block = observe_block(ex, cell, force=True)
            points[cell] = block if active() else {}
        return points[cell]

    candidates: dict[Cell, dict] = {}
    sources: dict[Cell, dict] = {}
    contradicted: dict[Cell, dict] = {}
    seeds: dict[Cell, int] = {}
    markers = []

    def direct(rows, *, filtered):
        to_read = []
        for rank, row in enumerate(rows, 1):
            name = bare(row.get("name"))
            if name not in _LIQUID and name != _CAULDRON:
                continue
            cell = block_cell(row["pos"])
            candidates.setdefault(cell, row)
            scanned_level = _level(row)
            if filtered and name in _LIQUID and scanned_level not in (None, 0):
                continue  # Mock or legacy endpoint ignored the filter; defer flow reads.
            if not memo.lava_cooling(cell, dimension=dim):
                to_read.append((rank, row, name, cell, scanned_level))
        if to_read and has_batch_get_blocks(ex.client):
            missing = [cell for _, _, _, cell, _ in to_read if cell not in points]
            points.update(get_cached_blocks(ex, missing, dimension=dim, force=True))
        for rank, row, name, cell, scanned_level in to_read:
            if not active():
                return
            block = point(cell)
            observed_name = bare(block.get("name"))
            if is_lava_bucket_source(observed_name, block.get("properties")):
                if cell not in sources:
                    sources[cell] = block
                    if rank > 12:
                        markers.append(("C-706", "扩大扫描后在前 12 个候选之外看到岩浆源"))
                    props = row.get("properties")
                    if name == "lava" and (not isinstance(props, Mapping) or props.get("level") is None):
                        markers.append(("C-706", "实读缺属性岩浆候选，确认可装桶源格"))
                    if filtered and name == observed_name == "lava" and scanned_level == 0:
                        markers.append(("C-1304", "按 level=0 过滤扫描并实读确认岩浆源格"))
            else:
                if observed_name in _LIQUID and (level := _level(block)):
                    seeds[cell] = level
                if block and is_lava_bucket_source(name, row.get("properties")):
                    # field's passive harvesting has seen this claimed source;
                    # only a fresh contradiction can remove it from the ledger.
                    contradicted[cell] = block

    direct(scan["blocks"], filtered=True)
    if not active():
        return invalid(scan)
    if not sources:
        fallback = scan_blocks(ex, state, ("lava", _CAULDRON), radius=radius, limit=limit, verify=False)
        if not same_site(fallback):
            return invalid(scan)
        # Some finders return the same lean row in both scans. Reuse point reads
        # within this one discovery, but let new scan rows contribute candidates.
        direct(fallback["blocks"], filtered=False)
        if not sources:
            # A filter-ignoring backend may have returned a flow only in the first pass.
            direct(scan["blocks"], filtered=False)
        if not sources:
            for cell, block in _upstream(seeds, point):
                sources[cell] = block
            if sources:
                markers.append(("C-1304", "沿实读流浆反查三格内上游并确认岩浆源格"))

    if not active():
        return invalid(scan)
    for cell, block in contradicted.items():
        if cell not in sources:
            memo.observe_lava(cell, block, dimension=dim, fresh=True)
    for cell, block in sources.items():
        memo.observe_lava(cell, block, dimension=dim, fresh=True)
    for marker in markers:
        card_hit(*marker)
    return list(sources), {**scan, "status": "found" if candidates else "unknown",
                           "blocks": list(candidates.values())}
