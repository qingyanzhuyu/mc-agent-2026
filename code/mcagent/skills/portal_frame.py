"""Geometry of a minimum (cornerless) Nether portal frame."""
from dataclasses import dataclass

from .sightline import Cell

RING = ((1, 0), (2, 0), (0, 1), (3, 1), (0, 2), (3, 2), (0, 3), (3, 3), (1, 4), (2, 4))
PORTAL_FRAME_SIZE = len(RING)


@dataclass(frozen=True)
class Frame:
    base: Cell
    axis: str

    def at(self, u, v):
        x, y, z = self.base
        return x + (u if self.axis == "x" else 0), y + v, z + (u if self.axis == "z" else 0)

    @property
    def ring(self):
        return tuple(self.at(u, v) for u, v in RING)

    @property
    def inside(self):
        return tuple(self.at(u, v) for u in (1, 2) for v in (1, 2, 3))
