"""Section-backed evidence for mining probes, with the ordinary block API as fallback."""
from __future__ import annotations

from collections.abc import Mapping

from ..cardhit import card_hit
from ..client import ApiError, Client
from .items import bare
from .observations import observe_block
from .sightline import block_cell
from .terrain_scan import OCCLUDED, WATERLOGGABLE_OR_SNOW_PROPS
from .voxel_cache import get_block_snapshot, get_cached_blocks


MINING_PROBE_MAX_AGE_S = 0.35


def has_mining_view(ex) -> bool:
    client = getattr(ex, "client", None)
    return issubclass(type(client), Client) and client.cfg.block_cache_ttl_s > 0


def _dimension(ex, state, dimension):
    if dimension is not None:
        return dimension
    status = getattr(state if state is not None else getattr(ex, "state", None), "st", None)
    return (status.get("dimension") or "overworld") if isinstance(status, Mapping) else None


def section_mining_blocks(ex, cells, *, state=None, dimension=None, force=False, need_props=True, opaque=(),
                          max_age_s: float | None = None):
    """Prefetch a probe-local snapshot; ``opaque`` opts into geometry-only blockers."""
    if not has_mining_view(ex):
        return {}
    view = ex.client.terrain_view
    dim = _dimension(ex, state, dimension)
    if need_props is not False:
        default_props = need_props is True
        props = WATERLOGGABLE_OR_SNOW_PROPS if default_props else need_props
        if opaque is True:
            cells = opaque = tuple(cells)
        blocks = view.blocks(cells, need_props=props, need_harvest=False,
                             solid_only=opaque or (), max_age_s=0 if force else max_age_s, dimension=dim)
        if blocks:
            for block in blocks.values():
                # Reach/harvest metadata must come from an actual single-block read.
                block.pop("harvest_tool_ok", None)
                # The view still omits properties on named blocks with irrelevant states.
                if default_props and "properties" not in block and block["name"] != OCCLUDED:
                    card_hit("C-666", "采矿包络复用明确实名的无关状态方块，免逐格读取")
                    default_props = False
            card_hit("C-487", "采矿安全包络复用区块段快照，缺少所需状态时逐格复核")
        return blocks
    names = _section_names(view, cells, dim, force, opaque, max_age_s)
    return {cell: {"name": name} for cell, name in names.items()}


def _section_names(view, cells, dim, force, opaque, max_age_s):
    names = view.prefetch_names(cells, dimension=dim, force=force, opaque=opaque, max_age_s=max_age_s)
    if names:
        card_hit("C-487", "采矿名称条件使用区块段快照，不逐格读取")
        if "occluded" in names.values():
            card_hit("C-487", "矿井几何判断只使用遮蔽格的实体证据")
    return names


def _opaque_cell(cell, opaque) -> bool:
    """True when the caller allowed this cell to be an anonymous solid (C-1504)."""
    return opaque is True or cell in opaque


def mining_blocks(ex, cells, *, state=None, dimension=None, force=False, need_props=True, opaque=(), snapshot=None,
                  max_age_s: float | None = None):
    """Resolve occluded cells only when the caller needs safety state; trust explicit geometry cells."""
    cells = tuple(cells)
    if not has_mining_view(ex):
        return get_cached_blocks(ex, cells, state=state, dimension=dimension, force=force or max_age_s is not None)
    geometry_only = need_props is False
    if geometry_only:
        opaque = True
    if snapshot is not None and max_age_s is None:
        # Keep fallback reads inside the same probe window as the shared snapshot.
        max_age_s = MINING_PROBE_MAX_AGE_S
    blocks = (
        section_mining_blocks(ex, cells, state=state, dimension=dimension, force=force,
                              need_props=need_props, opaque=opaque, max_age_s=max_age_s)
        if snapshot is None else {
            cell: block for cell in cells if (block := snapshot.get(cell)) is not None
            and (geometry_only or block.get("name") != OCCLUDED or _opaque_cell(cell, opaque))
        }
    )
    if (geometry_only or opaque) and any(block.get("name") == OCCLUDED for block in blocks.values()):
        card_hit("C-1504", "遮蔽格按实心几何信任，省去逐格 /get_block 回退")
    missing = [cell for cell in cells if cell not in blocks]
    if missing:
        blocks.update(ex.client.get_blocks_batch(missing, use_sections=False,
                                                 max_age_s=0 if force else max_age_s))
    return blocks


def mining_names(ex, cells, *, state=None, dimension=None, force=False, opaque=(), snapshot=None,
                 max_age_s: float | None = None):
    if snapshot is None and has_mining_view(ex):
        cells = tuple(cells)
        names = _section_names(ex.client.terrain_view, cells, _dimension(ex, state, dimension), force, opaque, max_age_s)
        missing = [cell for cell in cells if cell not in names]
        if missing:
            names.update((cell, bare(block.get("name"))) for cell, block in
                         ex.client.get_blocks_batch(missing, use_sections=False,
                                                    max_age_s=0 if force else max_age_s).items())
        return names
    blocks = mining_blocks(ex, cells, state=state, dimension=dimension, force=force,
                           need_props=False, opaque=opaque, snapshot=snapshot, max_age_s=max_age_s)
    return {cell: bare(block.get("name")) for cell, block in blocks.items()}


def mining_block(ex, cell, *, force=False, dimension=None, strict=False, need_props=True, snapshot=None,
                 max_age_s: float | None = None) -> dict:
    """Read one cell (or an ordered fallback after a sparse section prefetch)."""
    pos = block_cell(cell)
    if snapshot is None:
        snapshot = section_mining_blocks(ex, (pos,), dimension=dimension, force=force,
                                         need_props=need_props, max_age_s=max_age_s)
    if pos in snapshot:
        return snapshot[pos]
    if not has_mining_view(ex):
        force = force or max_age_s is not None
        if strict:
            return get_block_snapshot(ex.client, list(pos), force=force, dimension=dimension)
        return observe_block(ex, list(pos), force=force)
    try:
        return ex.client.get_block(pos, max_age_s=0 if force else max_age_s, use_sections=False)
    except ApiError as exc:
        if strict or exc.code not in ("not_loaded", "not_ready"):
            raise
        return {}


def mining_name(ex, cell, *, force=False, dimension=None, strict=False, snapshot=None,
                max_age_s: float | None = None) -> str:
    return bare(mining_block(ex, cell, force=force, dimension=dimension, strict=strict, need_props=False,
                             snapshot=snapshot, max_age_s=max_age_s).get("name"))
