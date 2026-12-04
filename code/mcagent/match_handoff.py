"""File protocol between the match supervisor and one bot process."""
from __future__ import annotations

import json
import math
from pathlib import Path

REQUEST = 'handoff.request'
READY = 'handoff.ready'
HANDOFF_TIMEOUT = 600.0
REASONS = frozenset({'relog', 'safe', 'timeout'})


def read_record(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_record(path: Path, value: dict) -> None:
    # Each file has a single writer. Readers only see a complete record.
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def wall_stamp(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value < math.inf


def checkpoint_loadable(path: Path) -> bool:
    from .skills.world_memo import WorldResourceMemo

    try:
        return WorldResourceMemo().load_checkpoint(path, furnace_leases_out=[], log=lambda _: None)
    except Exception:
        return False
