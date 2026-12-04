"""Skill-layer three-strike backoff for explicit block-target actions."""
from __future__ import annotations

from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure
from .sightline import block_cell

_PAUSE = 300.0
_LIMIT = 256
_NON_CELL_ERRORS = {
    "busy", "interrupted", "dead", "not_connected", "not_ready", "death_loop_cooldown",
    "unreachable_recent", "missing_item", "inventory_full", "rate_limited", "replan",
    "rate_limit", "safe_mode", "unauthorized", "server_changed",
}
_BOOKS = WeakKeyDictionary()


def _entries(state):
    scope = state.world_scope()
    entry = _BOOKS.get(state)
    if entry is None or entry[0] != scope:
        entry = _BOOKS[state] = scope, {}
    return entry[1]


def _active(entries, key, now):
    entry = entries.get(key)
    if entry is not None and entry[2] <= now:
        del entries[key]
        return None
    return entry


def cell_action_blocked(state, op, pos) -> bool:
    entries = _BOOKS.get(state)
    if entries is None or entries[0] != state.world_scope():
        return False
    entry = _active(entries[1], (op, block_cell(pos)), monotonic())
    return entry is not None and entry[1] == 3


def next_cell_retry(state, cells):
    """First expiry among banned targets inspected by this failed route search."""
    book = _BOOKS.get(state)
    if book is None or book[0] != state.world_scope():
        return None
    now = monotonic()
    return min((until for (_, cell), (_, strikes, until) in book[1].items()
                if strikes == 3 and until > now and cell in cells), default=None)


def attempt_cell_action(state, op, pos, call, *, block_on=()):
    """Wrap one Executor call; codes in block_on skip straight to cell backoff."""
    key = op, block_cell(pos)
    entries = _entries(state)
    entry = _active(entries, key, monotonic())
    if entry is not None and entry[1] == 3:
        detail = f"{op} {key[1]} 同码三连错，格子仍在退避"
        raise Replan(detail) from ApiError("unreachable_recent", detail)
    try:
        result = call()
    except (ApiError, Replan) as err:
        code, detail = failure(err)
        if (code.lower() in _NON_CELL_ERRORS or detail.get("dimension_changed")
                or detail.get("cause") in ("hurt", "death", "stop", "server_changed") or "抢占" in str(err)):
            entries.pop(key, None)
        else:
            strikes = 3 if code in block_on else entry[1] + 1 if entry is not None and entry[0] == code else 1
            entries.pop(key, None)
            if len(entries) >= _LIMIT:
                # Prefer evicting a partial streak over an active five-minute ban.
                evict = next((k for k, (_, n, _) in entries.items() if n < 3), next(iter(entries)))
                del entries[evict]
            entries[key] = code, strikes, monotonic() + _PAUSE
            if strikes == 3 and code not in block_on:
                card_hit("C-783", "同格同动作连错三次拉黑")
        raise
    entries.pop(key, None)
    return result
