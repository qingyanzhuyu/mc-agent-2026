"""Stronghold evidence from exposed blocks; a filled frame ring is not an active portal."""
from collections.abc import Mapping

from ..cardhit import card_hit
from ..runtime import Replan
from .items import bare
from .sightline import block_cell

BRICKS = ("stone_bricks", "cracked_stone_bricks", "mossy_stone_bricks")
PORTAL_SCAN_BLOCKS = ("end_portal", "end_portal_frame")
STRONGHOLD_SCAN_BLOCKS = (*PORTAL_SCAN_BLOCKS, "iron_bars", *BRICKS)
END_ENTRY_LANDMARKS = ("end_portal", "end_portal_ring", "end_portal_frame", "stronghold")
_NAMES = frozenset(STRONGHOLD_SCAN_BLOCKS)
_RING = tuple((dx, dz) for d in (-1, 0, 1) for dx, dz in ((d, -2), (d, 2), (-2, d), (2, d)))
_NEIGHBORS = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))


def known_end_entry(memo, *, confirmed_only=False):
    kinds = END_ENTRY_LANDMARKS[:2] if confirmed_only else END_ENTRY_LANDMARKS
    return any(memo.has_landmark(kind, dimension="overworld") for kind in kinds)


def _brick_patch(bricks):
    """At least four face-connected bricks in this detailed observation."""
    pending = set(bricks)
    for start in bricks:
        if start not in pending:
            continue
        pending.remove(start)
        queue = [start]
        for x, y, z in queue:
            for dx, dy, dz in _NEIGHBORS:
                cell = x + dx, y + dy, z + dz
                if cell not in pending:
                    continue
                pending.remove(cell)
                queue.append(cell)
                if len(queue) == 4:
                    return start
    return None


def record_stronghold(memo, rows, *, dimension, discoveries=None):
    """Consume (name, position, properties) rows from a single world observation."""
    if bare(dimension) != "overworld":
        return
    bricks, eyed = {}, set()

    def record(tag, cell, block):
        if memo.record_landmark(tag, cell, dimension="overworld", meta={"block": block}):
            card_hit("C-1078", f"暴露方块扫描记录 {tag}（{block}）")
            if discoveries is not None:
                discoveries.add(tag)

    for raw_name, pos, props in rows:
        name = bare(raw_name)
        if name not in _NAMES:
            continue
        try:
            cell = block_cell(pos)
        except Replan:
            continue
        if name in BRICKS:
            bricks[cell] = name
            continue
        record("stronghold", cell, name)
        if name != "iron_bars":
            record(name, cell, name)
        if (name == "end_portal_frame" and isinstance(props, Mapping)
                and str(props.get("eye", "")).lower() == "true"):
            eyed.add(cell)
    if (patch := _brick_patch(bricks)) is not None:
        record("stronghold", patch, bricks[patch])
    if len(eyed) >= 12:
        for x, y, z in sorted(eyed):
            # Every ring has a north middle frame two blocks from its center.
            if all((x + dx, y, z + 2 + dz) in eyed for dx, dz in _RING):
                record("end_portal_ring", (x, y, z + 2), "end_portal_frame")
