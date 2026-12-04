"""Stronghold evidence from exposed blocks; a filled frame ring is not an active portal."""
import math
from collections.abc import Mapping

from ..cardhit import card_hit
from ..runtime import Replan
from .items import bare
from .sightline import block_cell

BRICKS = ("stone_bricks", "cracked_stone_bricks", "mossy_stone_bricks")
PORTAL_SCAN_BLOCKS = ("end_portal", "end_portal_frame")
STRONGHOLD_MASONRY = (*BRICKS, *(f"infested_{b}" for b in BRICKS))
STRONGHOLD_ROOM_BLOCKS = (*STRONGHOLD_MASONRY, "iron_bars", "oak_door", "iron_door")
STRONGHOLD_SCAN_BLOCKS = (*PORTAL_SCAN_BLOCKS, *STRONGHOLD_ROOM_BLOCKS)
END_ENTRY_LANDMARKS = ("end_portal", "end_portal_ring", "end_portal_frame", "stronghold")
_NAMES = frozenset(STRONGHOLD_SCAN_BLOCKS)
_MASONRY = frozenset(STRONGHOLD_MASONRY)
_FEATURES = frozenset(STRONGHOLD_ROOM_BLOCKS)
_UNDERGROUND_Y = 40
_ROOM_RADIUS = 6
_LOOKALIKE_RADIUS = 32
_LOOKALIKE_TAGS = ("ruined_portal", "ocean_ruins", "warm_ocean_ruins", "igloo", "trail_ruins", "village")
_RING = tuple((dx, dz) for d in (-1, 0, 1) for dx, dz in ((d, -2), (d, 2), (-2, d), (2, d)))


def known_end_entry(memo, *, confirmed_only=False):
    kinds = END_ENTRY_LANDMARKS[:2] if confirmed_only else END_ENTRY_LANDMARKS
    return any(memo.has_landmark(kind, dimension="overworld") for kind in kinds)


def stronghold_detail_types(hits):
    """Choose a detail scan after the survey summary, keeping frames out of the masonry limit."""
    names = {hit["name"] for hit in hits}
    if "end_portal" in names:
        return ()
    if "end_portal_frame" in names:
        return PORTAL_SCAN_BLOCKS
    for hit in hits:
        if hit["name"] not in _MASONRY:
            continue
        try:
            if block_cell(hit["pos"])[1] <= _UNDERGROUND_Y:
                return STRONGHOLD_ROOM_BLOCKS
        except Replan:
            continue
    return ()


def _underground_anchor(memo, features):
    if len(set(features.values())) < 2:
        return None
    lookalikes = [cell for tag in _LOOKALIKE_TAGS for cell in memo.landmarks(tag, dimension="overworld")]
    candidates = {
        cell: name for cell, name in features.items()
        if not any(math.dist(cell, other) <= _LOOKALIKE_RADIUS for other in lookalikes)
    } if lookalikes else features
    for cell, name in candidates.items():
        if name in _MASONRY and any(
            other_name != name and math.dist(cell, other) <= _ROOM_RADIUS
            for other, other_name in candidates.items()
        ):
            return cell, name
    return None


def discard_legacy_surface_strongholds(landmarks):
    key = ("overworld", "stronghold")
    anchors = landmarks.get(key)
    if not anchors:
        return False
    portal_cells = [cell for tag in END_ENTRY_LANDMARKS[:-1]
                    for cell, _ in landmarks.get(("overworld", tag), ())]
    kept = [
        (cell, meta) for cell, meta in anchors
        if cell[1] <= 50 or bare(meta.get("block")) in PORTAL_SCAN_BLOCKS
        or any(math.dist(cell, portal) <= 8 for portal in portal_cells)
    ]
    if len(kept) == len(anchors):
        return False
    if kept:
        landmarks[key] = kept
    else:
        del landmarks[key]
    card_hit("C-1078", "载入台账时清除无门证据的高位要塞锚点")
    return True


def record_stronghold(memo, rows, *, dimension, discoveries=None, radar=False):
    """Consume (name, position, properties) rows from a single world observation."""
    if bare(dimension) != "overworld":
        return
    features, eyed = {}, set()
    portal_seen = False

    def record(tag, cell, block, *, evidence=None):
        meta = {"block": block}
        if radar and tag == "stronghold":
            meta["radar"] = True
        if memo.record_landmark(tag, cell, dimension="overworld", meta=meta):
            card_hit("C-1078", f"暴露方块扫描记录 {tag}（{evidence or block}）")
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
        if name in _FEATURES:
            if cell[1] <= _UNDERGROUND_Y:
                features[cell] = name
            continue
        portal_seen = True
        record("stronghold", cell, name)
        record(name, cell, name)
        if (name == "end_portal_frame" and isinstance(props, Mapping)
                and str(props.get("eye", "")).lower() == "true"):
            eyed.add(cell)
    if not portal_seen and (anchor := _underground_anchor(memo, features)) is not None:
        cell, name = anchor
        record("stronghold", cell, name, evidence="地下近邻混合指纹，且远离易混淆地标")
    if len(eyed) >= 12:
        for x, y, z in sorted(eyed):
            # Every ring has a north middle frame two blocks from its center.
            if all((x + dx, y, z + 2 + dz) in eyed for dx, dz in _RING):
                record("end_portal_ring", (x, y, z + 2), "end_portal_frame")
