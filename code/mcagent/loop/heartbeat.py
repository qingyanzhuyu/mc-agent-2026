"""Heartbeat written by the supervised main loop, not a background worker."""
from __future__ import annotations

from pathlib import Path

from ..match_handoff import write_record


class LoopHeartbeat:
    def __init__(self, run_dir: Path):
        self.path = run_dir / 'heartbeat.json'
        self.next_at = float('-inf')
        self.online_at: float | None = None

    def tick(self, now: float, wall: float, skill: str | None, *, ready: bool, force: bool = False) -> None:
        if now < self.next_at and not force:
            return
        if ready and self.online_at is None:
            self.online_at = wall
        write_record(self.path, {'time': wall, 'skill': skill, 'online_at': self.online_at})
        self.next_at = now + 1.0
