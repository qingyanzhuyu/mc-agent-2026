"""Persistent heading and waypoint ranking for a woodless surface start."""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..cardhit import card_hit
from .items import bare


def observe_breakout_timber(client, memo, st, dimension, *, scan, usable_pos):
    """Return (wood structure seen, fresh timber scan ingested)."""
    # Do not treat a crafted workstation alone as a new village.
    if any(
        e.tag == "village" and e.block in ("hay_block", "bell") and math.dist(st["pos"], e.pos) <= 128
        for e in memo.query("structure", dimension=dimension)
    ):
        return True, False
    if scan is None:
        return False, False

    # The untyped summary can omit sparse trees on dense terrain (API §3.3).
    radius, types = scan
    timber = client.find_blocks(types=list(types), radius=radius, limit=32)
    if not timber.get("blocks"):
        return False, False
    memo.ingest_find_blocks(timber, dimension=dimension, origin=st)
    return any(bare(b.get("name")).endswith("_planks") and usable_pos(b.get("pos"))
               for b in timber["blocks"]), True


@dataclass(frozen=True, slots=True)
class ScoutBreakout:
    # None records a failed wood search, before the first dry scout chooses a heading.
    heading: int | None = None  # Degrees from +X toward +Z (clockwise on the map).
    blocked_hops: int = 0

    @classmethod
    def choose(cls, origin, spawn, ground_positions) -> ScoutBreakout:
        def cost(p):
            x, y, z = p[0] + 0.5, p[1] + 1, p[2] + 0.5
            dy = abs(y - origin[1])
            return dy > 1, not _outward(origin, spawn, x, z), dy, abs(math.hypot(x - origin[0], z - origin[2]) - 11)

        floor = min(ground_positions, key=cost)
        angle = math.atan2(floor[2] + 0.5 - origin[2], floor[0] + 0.5 - origin[0])
        return cls(round(math.degrees(angle)) % 360)

    def after_hop(self, *, advanced: bool) -> ScoutBreakout:
        if advanced:
            return ScoutBreakout(self.heading) if self.blocked_hops else self
        if self.blocked_hops == 2:
            card_hit("C-392", "无木突围连续三跳受阻，顺时针换向 60°")
            return ScoutBreakout((self.heading + 60) % 360)
        return ScoutBreakout(self.heading, self.blocked_hops + 1)


def _outward(origin, spawn, x, z):
    return (x - spawn[0]) ** 2 + (z - spawn[2]) ** 2 > (origin[0] - spawn[0]) ** 2 + (origin[2] - spawn[2]) ** 2


def projection(direction, origin, dest):
    return direction[0] * (dest[0] - origin[0]) + direction[1] * (dest[2] - origin[2])


def forward_waypoint(direction, origin, dest):
    forward = projection(direction, origin, dest)
    across = direction[0] * (dest[2] - origin[2]) - direction[1] * (dest[0] - origin[0])
    return forward >= 3.0 and abs(across) <= forward


def waypoint_rank(direction, origin, spawn, floor):
    x, y, z = floor[0] + 0.5, floor[1] + 1, floor[2] + 0.5
    dx, dz = x - origin[0], z - origin[2]
    forward = direction[0] * dx + direction[1] * dz
    across = abs(direction[0] * dz - direction[1] * dx)
    # Favor ~11-block hops before the movement router's 12-block segmentation threshold.
    score = forward - across * 0.5 - abs(y - origin[1]) * 2 - max(0, math.dist(origin, (x, y, z)) - 11) * 1.5
    return not _outward(origin, spawn, x, z), -score
