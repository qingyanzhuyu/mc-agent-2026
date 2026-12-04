"""Decision-local section evidence with the ordinary block reader as fallback.

Keep a snapshot only until the next action. Callers keep their own stance and
hazard predicates; this module does not classify a block as safe to walk or dig.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from ..cardhit import card_hit
from ..client import ApiError, Client
from .block_table import BLOCK_TABLE, NAV_STATE_BLOCKS
from .terrain_view import Cell, TerrainView
from .voxel_cache import client_get_blocks_batch, get_block_snapshot

OCCLUDED = 'occluded'
READ_ONLY_TERRAIN_MAX_AGE_S = 0.35
_Props = bool | Callable[[str], bool]


def WATERLOGGABLE_OR_SNOW_PROPS(name: str) -> bool:
    """Require point evidence for states that affect water or collision."""
    if name == OCCLUDED:
        return False
    if name in NAV_STATE_BLOCKS or (info := BLOCK_TABLE.get(name)) is None:
        return True
    if info.has_states:
        card_hit('C-547', '分段终点仅有无关状态，直接采用区块段方块名')
    return False


def has_terrain_view(client) -> bool:
    return (issubclass(type(client), Client) and client.cfg.block_cache_ttl_s > 0
            and isinstance(client.terrain_view, TerrainView) and client.supports('get_section') is not False)


def section_names(client, cells: Iterable[Cell], *, reason: str, dimension: str | None = None,
                  force: bool = False, max_age_s: float | None = None,
                  token_wait_until: float | None = None,
                  on_token_wait: Callable[[], None] | None = None,
                  on_token_timeout: Callable[[], None] | None = None) -> dict[Cell, str]:
    """Prefetch each relevant section once, then use the returned local snapshot."""
    if has_terrain_view(client) and (names := client.terrain_view.prefetch_names(
        cells, dimension=dimension, force=force, opaque=True, max_age_s=max_age_s,
        token_wait_until=token_wait_until, on_token_timeout=on_token_timeout,
        on_token_wait=on_token_wait,
    )):
        card_hit('C-488', reason)
        return names
    return {}


def section_block(names: Mapping[Cell, str], cell: Cell, *, need_props: _Props = False,
                  opaque: bool = True) -> dict | None:
    """Name/geometry only; a state check must not see fabricated properties."""
    name = names.get(cell)
    if not name or (name == OCCLUDED and not opaque):
        return None
    if need_props is True or (callable(need_props) and need_props(name)):
        info = BLOCK_TABLE.get(name)
        if info is None or info.has_states:
            return None
        return {'name': name, 'properties': {}}
    return {'name': name}


def _ordinary_block(client, cell, *, cache, dimension, force, require_snapshot, max_age_s):
    if issubclass(type(client), Client):
        # Section evidence was already attempted. Do not cold-probe it again
        # on a failed section or on a cell that needs actual block state.
        return client._read_block(cell, use_cache=not force, terrain_fallback=True, max_age_s=max_age_s)
    force = force or max_age_s is not None  # Legacy cache has no bounded-age read.
    if cache is not None:
        return cache.get_block(client, cell, dimension=dimension or 'overworld', force=force,
                               require_snapshot=require_snapshot)
    return get_block_snapshot(client, cell, force=force, dimension=dimension)


def terrain_block(client, cell: Cell, *, reason: str, cache=None, dimension: str | None = None,
                  force: bool = False, need_props: _Props = False, opaque: bool = True,
                  names: Mapping[Cell, str] | None = None, require_snapshot: bool = False,
                  max_age_s: float | None = None) -> dict:
    cell = tuple(cell)
    if names is None:
        names = section_names(client, (cell,), reason=reason, dimension=dimension, force=force,
                              max_age_s=max_age_s)
    block = section_block(names, cell, need_props=need_props, opaque=opaque)
    if block is not None:
        return block
    try:
        block = _ordinary_block(client, cell, cache=cache, dimension=dimension, force=force,
                                require_snapshot=require_snapshot or bool(need_props), max_age_s=max_age_s)
        return block if isinstance(block, dict) else {}
    except ApiError as err:
        if err.code in ('not_loaded', 'not_ready'):
            return {}
        raise


def terrain_blocks(client, cells: Iterable[Cell], *, reason: str, cache=None,
                   dimension: str | None = None, force: bool = False, need_props: _Props = False,
                   opaque: bool = True, names: Mapping[Cell, str] | None = None,
                   require_snapshot: bool = False, max_age_s: float | None = None) -> dict[Cell, dict]:
    cells = tuple(dict.fromkeys(tuple(cell) for cell in cells))
    if not cells:
        return {}
    if names is None:
        names = section_names(client, cells, reason=reason, dimension=dimension, force=force,
                              max_age_s=max_age_s)
    if not issubclass(type(client), Client):
        force = force or max_age_s is not None
        if cache is not None:
            return cache.get_blocks_batch(client, cells, dimension=dimension or 'overworld',
                                          force=force, require_snapshot=require_snapshot or bool(need_props))
        return client_get_blocks_batch(client, cells, use_cache=not force, dimension=dimension)
    out, missing = {}, []
    for cell in cells:
        if (block := section_block(names, cell, need_props=need_props, opaque=opaque)) is None:
            missing.append(cell)
        else:
            out[cell] = block
    if missing:
        out.update(client.get_blocks_batch(missing, use_cache=not force, use_sections=False,
                                           max_age_s=max_age_s))
    return out
