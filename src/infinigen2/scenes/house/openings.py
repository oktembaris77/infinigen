# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class OpeningSpec:
    kind: Literal["door", "window"]
    wall: int
    width: float
    height: float
    position: float = 0.5
    sill: float = 0.0
    angle: float = 0.0
    locked: bool = True

    def __post_init__(self):
        if self.kind not in ("door", "window"):
            raise ValueError("Opening kind must be door or window")
        if type(self.wall) is not int or self.wall < 0:
            raise ValueError("Opening wall must be a nonnegative wall index")
        if type(self.locked) is not bool:
            raise ValueError("Opening locked must be a boolean")
        values = (self.width, self.height, self.position, self.sill, self.angle)
        if not all(type(value) in (int, float) and isfinite(value) for value in values):
            raise ValueError(
                "Opening dimensions, position, sill and angle must be finite numbers"
            )
        minimum_width = 0.6 if self.kind == "door" else 0.2
        if self.width < minimum_width or self.height < 0.2:
            raise ValueError("Opening is too small")
        if not 0 < self.position < 1 or self.sill < 0:
            raise ValueError(
                "Opening position must be inside the wall and sill cannot be negative"
            )
        if self.kind == "door" and (self.sill != 0 or not -135 <= self.angle <= 135):
            raise ValueError(
                "Doors require zero sill and a swing between -135 and 135 degrees"
            )
        if self.kind == "window" and self.angle != 0:
            raise ValueError("Window swing is unavailable")

    def check_fit(self, wall_length: float, room_height: float) -> None:
        center = self.position * wall_length
        if min(center, wall_length - center) < self.width / 2 + 0.05:
            raise ValueError(
                f"Opening on wall {self.wall} leaves insufficient end clearance"
            )
        if self.sill + self.height > room_height - 0.05:
            raise ValueError(
                f"Opening on wall {self.wall} exceeds the usable wall height"
            )


def parse_openings(payload) -> tuple[OpeningSpec, ...]:
    if not isinstance(payload, list) or not all(
        isinstance(item, dict) for item in payload
    ):
        raise ValueError("Openings must be a list of objects")
    result = tuple(OpeningSpec(**item) for item in payload)
    if len({opening.wall for opening in result}) != len(result):
        raise ValueError("Only one explicit opening per wall is supported")
    return result
