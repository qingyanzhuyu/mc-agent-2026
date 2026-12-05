"""Read-phase snapshots for shelter decisions, with §3.4 fallback for missing evidence."""

from ..cardhit import card_hit
from ..client import ApiError, Client
from .block_table import BLOCK_TABLE
from .observations import observe_block
from .voxel_cache import client_get_blocks_batch


def needs_dry_state(name):
    # Generated dynamic_state includes every block with a waterlogged state.
    return name == "snow" or BLOCK_TABLE[name].dynamic_state


def section_blocks(client, cells, *, dimension=None, force=False, needs_state=None, solid_only=(), reason):
    """Prefetch distinct sections once; return only evidence sufficient for this decision.

    Only explicitly selected geometry cells may retain the opaque marker. Named
    material checks and reads needing properties use §3.4 for missing evidence.
    """
    if not issubclass(type(client), Client) or client.cfg.block_cache_ttl_s <= 0:
        return {}
    # blocks() groups the prefetch and captures the local snapshot in one operation.
    # Calling prefetch() separately would repeat failed (and forced) section requests.
    view = client.terrain_view
    blocks = view.blocks(cells, dimension=dimension, max_age_s=0 if force else None,
                         need_props=needs_state or False, need_harvest=False, solid_only=solid_only)
    if blocks:
        card_hit("C-486", reason)
    return blocks


def point_block(client, cell, *, force=False):
    """Use §3.4 directly, without trying a failed section fetch again."""
    if issubclass(type(client), Client):
        return client.get_block(cell, use_cache=not force, use_sections=False)
    if force:
        return client.get_block(list(cell), use_cache=False)
    return client.get_block(list(cell))


def point_block_or_empty(ex, cell, *, force=False):
    """Match observe_block's single-read error policy without repeating a section read."""
    if not issubclass(type(ex.client), Client):
        return observe_block(ex, cell, force=force)
    try:
        return point_block(ex.client, cell, force=force)
    except ApiError as exc:
        if exc.code in ("not_loaded", "not_ready"):
            return {}
        raise


def point_blocks(client, cells, *, force=False, max_age_s=None):
    """Batch the old point reads only for cells a section didn't resolve."""
    if not cells:
        return {}
    if not issubclass(type(client), Client):
        return client_get_blocks_batch(client, cells, use_cache=not force)
    return client.get_blocks_batch(cells, use_cache=not force, use_sections=False, max_age_s=max_age_s)


def shelter_blocks(client, cells, *, dimension=None, force=False, needs_state=None, solid_only=(), reason,
                   point_max_age_s=None):
    cells = tuple(dict.fromkeys(cells))
    blocks = section_blocks(client, cells, dimension=dimension, force=force,
                            needs_state=needs_state, solid_only=solid_only, reason=reason)
    if len(blocks) < len(cells):
        blocks.update(point_blocks(client, [p for p in cells if p not in blocks],
                                   force=force and point_max_age_s is None, max_age_s=point_max_age_s))
    # Sections are grouped spatially; callers may use input order to break ties.
    return {p: blocks.get(p, {}) for p in cells}


def shelter_block(client, cell, *, dimension=None, force=False, needs_state=None, reason):
    """Single-cell action guard; unlike a scan, propagate single-read errors."""
    blocks = section_blocks(client, (cell,), dimension=dimension, force=force,
                            needs_state=needs_state, reason=reason)
    if cell in blocks:
        return blocks[cell]
    return point_block(client, cell, force=force)
