"""Ordered wide-cylinder alternatives shared by direct and one-sweep retrieval."""

from dataclasses import dataclass
from itertools import product

PITCHES = (0, 8, 16, 24, 32, -8)
HEIGHTS_MM = (25, 34, 18)
OPENINGS = (39, 33)


@dataclass(frozen=True)
class Variant:
    pitch: int
    height: int
    opening: float

    @property
    def name(self):
        return f"{self.pitch}/{self.height}/{self.opening:g}"


def variants(standard, narrow):
    if standard == narrow:
        raise ValueError("Expected distinct gripper openings")
    for pitch, height, opening in product(PITCHES, HEIGHTS_MM, (standard, narrow)):
        if (pitch, height, opening) != (0, 25, standard):
            yield Variant(pitch, height, opening)
