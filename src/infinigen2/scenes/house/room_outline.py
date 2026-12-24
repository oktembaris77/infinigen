# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from math import isfinite, sqrt

from infinigen2.scenes.house.floor_plan import PolygonRings

_RECTANGLE = ((0, 0), (1, 0), (1, 1), (0, 1))
_OUTLINES = {
    "square": _RECTANGLE,
    "rectangle": _RECTANGLE,
    "l": ((0, 0), (1, 0), (1, 0.46), (0.46, 0.46), (0.46, 1), (0, 1)),
    "u": (
        (0, 0),
        (1, 0),
        (1, 1),
        (0.69, 1),
        (0.69, 0.46),
        (0.31, 0.46),
        (0.31, 1),
        (0, 1),
    ),
    "t": (
        (0.31, 0),
        (0.69, 0),
        (0.69, 0.52),
        (1, 0.52),
        (1, 1),
        (0, 1),
        (0, 0.52),
        (0.31, 0.52),
    ),
    "z": (
        (0, 0),
        (0.67, 0),
        (0.67, 0.37),
        (1, 0.37),
        (1, 1),
        (0.33, 1),
        (0.33, 0.63),
        (0, 0.63),
    ),
    "diagonal": ((0, 0), (1, 0), (1, 0.62), (0.72, 1), (0, 1)),
}
ROOM_SHAPES = tuple(_OUTLINES)


def room_outline(shape: str, width: float, depth: float) -> PolygonRings:
    """Scale an unclosed counterclockwise wall centerline to the room dimensions."""
    if not all(isfinite(size) and size > 0 for size in (width, depth)):
        raise ValueError("Room width and depth must be finite and positive")
    vertices = _OUTLINES.get(shape.lower())
    if vertices is None:
        raise ValueError(f"Unknown room shape {shape!r}")
    if shape.lower() == "square":
        width = depth = sqrt(width * depth)
    return (tuple((x * width, y * depth) for x, y in vertices),)
