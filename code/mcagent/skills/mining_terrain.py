"""Section-backed evidence for mining probes, with the ordinary block API as fallback."""
from __future__ import annotations

from collections.abc import Mapping

from ..cardhit import card_hit
from ..client import ApiError, Client
from .items import bare
from .observations import observe_block
from .sightline import block_cell
from .voxel_cache import get_block_snapshot, get_cached_blocks


def has_mining_view(ex) -> bool:
    client = getattr(ex, "client", None)
    return issubclass(type(client), Client) and client.cfg.block_cache_ttl_s > 0


def _dimension(ex, state, dimension):
    if dimension is not None:
        return dimension
    status = getattr(state if state is not None else getattr(ex, "state", None), "st", None)
    return (status.get("dimension") or "overworld") if isinstance(status, Mapping) else None


def section_mining_blocks(ex, cells, *, state=None, dimension=None, force=False, need_props=True, opaque=()):
    """Prefetch the probe's sections once. Omits cells requiring the legacy observation."""
    if not has_mining_view(ex):
        return {}
    view = ex.client.terrain_view
    dim = _dimension(ex, state, dimension)
    if need_props:
        blocks = view.blocks(cells, need_props=True, need_harvest=False,
                             max_age_s=0 if force else None, dimension=dim)
        if blocks:
            for block in blocks.values():
                # Reach/harvest metadata must come from an actual single-block read.
                block.pop("harvest_tool_ok", None)
            card_hit("C-487", "采矿安全包络用区块段复用无状态方块，状态方块保留逐格复核")
        return blocks
    return {cell: {"name": name} for cell, name in _section_names(view, cells, dim, force, opaque).items()}


def _section_names(view, cells, dim, force, opaque):
    names = view.prefetch_names(cells, dimension=dim, force=force, opaque=opaque)
    if names:
        card_hit("C-487", "采矿名称条件使用区块段快照，不逐格读取")
        if "occluded" in names.values():
            card_hit("C-487", "矿井几何判断只使用遮蔽格的实体证据")
    return names


def mining_blocks(ex, cells, *, state=None, dimension=None, force=False, need_props=True, opaque=(), snapshot=None):
    cells = tuple(cells)
    if not has_mining_view(ex):
        return get_cached_blocks(ex, cells, state=state, dimension=dimension, force=force)
    blocks = (
        section_mining_blocks(ex, cells, state=state, dimension=dimension, force=force,
                              need_props=need_props, opaque=opaque)
        if snapshot is None else {cell: snapshot[cell] for cell in cells if cell in snapshot}
    )
    missing = [cell for cell in cells if cell not in blocks]
    if missing:
        blocks.update(ex.client.get_blocks_batch(missing, use_cache=not force, use_sections=False))
    return blocks


def mining_names(ex, cells, *, state=None, dimension=None, force=False, opaque=(), snapshot=None):
    if snapshot is None and has_mining_view(ex):
        cells = tuple(cells)
        names = _section_names(ex.client.terrain_view, cells, _dimension(ex, state, dimension), force, opaque)
        missing = [cell for cell in cells if cell not in names]
        if missing:
            names.update((cell, bare(block.get("name"))) for cell, block in
                         ex.client.get_blocks_batch(missing, use_cache=not force, use_sections=False).items())
        return names
    blocks = mining_blocks(ex, cells, state=state, dimension=dimension, force=force,
                           need_props=False, opaque=opaque, snapshot=snapshot)
    return {cell: bare(block.get("name")) for cell, block in blocks.items()}


def mining_block(ex, cell, *, force=False, dimension=None, strict=False, need_props=True, snapshot=None) -> dict:
    """Read one cell (or an ordered fallback after a sparse section prefetch)."""
    pos = block_cell(cell)
    if snapshot is None:
        snapshot = section_mining_blocks(ex, (pos,), dimension=dimension, force=force, need_props=need_props)
    if pos in snapshot:
        return snapshot[pos]
    if not has_mining_view(ex):
        if strict:
            return get_block_snapshot(ex.client, list(pos), force=force, dimension=dimension)
        return observe_block(ex, list(pos), force=force)
    try:
        return ex.client.get_block(pos, max_age_s=0 if force else None, use_sections=False)
    except ApiError as exc:
        if strict or exc.code not in ("not_loaded", "not_ready"):
            raise
        return {}


def mining_name(ex, cell, *, force=False, dimension=None, strict=False, snapshot=None) -> str:
    return bare(mining_block(ex, cell, force=force, dimension=dimension, strict=strict, need_props=False,
                             snapshot=snapshot).get("name"))
