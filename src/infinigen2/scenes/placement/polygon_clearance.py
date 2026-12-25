# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from collections.abc import Iterable
from itertools import pairwise
from math import isfinite

import numpy as np
import procfunc as pf
import shapely
from shapely.geometry.base import BaseGeometry

DEFAULT_PASSAGE_WIDTH = 0.60


def world_footprint(obj: pf.MeshObject) -> BaseGeometry:
    """Conservative footprint of the complete oriented Blender bounding box."""
    corners = pf.ops.attr.bbox_corners(obj, global_coords=True)
    return shapely.MultiPoint(corners[:, :2]).convex_hull


def footprint_inside(
    region: BaseGeometry, obj: pf.MeshObject, tolerance: float = 0.01
) -> bool:
    return region.buffer(tolerance).covers(world_footprint(obj))


def passage_regions(
    region: BaseGeometry,
    obstacles: Iterable[BaseGeometry],
    width: float = DEFAULT_PASSAGE_WIDTH,
) -> tuple[BaseGeometry, ...]:
    """Connected areas in which the center of a circle of diameter width can move."""
    if not isfinite(width) or width <= 0:
        raise ValueError("Passage width must be finite and positive")
    radius = width / 2
    clear = region.buffer(-radius)
    grown = shapely.union_all([obstacle.buffer(radius) for obstacle in obstacles])
    components = shapely.get_parts(clear.difference(grown))
    return tuple(
        part for part in components if part.geom_type == "Polygon" and part.area > 0
    )


def doorway_approach(region, center):
    point = shapely.Point(center)
    edges = pairwise(shapely.orient_polygons(region).exterior.coords)
    start, end = min(edges, key=lambda edge: shapely.LineString(edge).distance(point))
    # Shared doors store a wall centerline point. Clearance starts at the
    # actual room-side edge of that wall.
    edge = shapely.LineString([start, end])
    position = edge.interpolate(edge.project(point))
    x, y = np.subtract(end, start)
    return (position.x, position.y), np.array([-y, x]) / np.hypot(x, y)


def entrance_reachable(
    regions: Iterable[BaseGeometry],
    position: tuple[float, float],
    inward: tuple[float, float],
    width: float = DEFAULT_PASSAGE_WIDTH,
) -> bool:
    """Check an inside approach point in a connected usable passage region."""
    depth = width / 2 + 0.05
    point = shapely.Point(
        position[0] + depth * inward[0], position[1] + depth * inward[1]
    )
    return any(
        part.buffer(0.002).covers(point) and not part.buffer(-width / 2).is_empty
        for part in regions
    )


def audit_polygon_passage(
    region: BaseGeometry,
    obstacles: Iterable[BaseGeometry],
    width: float = DEFAULT_PASSAGE_WIDTH,
) -> dict:
    """Require a usable path and keep substantial standing areas connected."""
    regions = passage_regions(region, obstacles, width)
    # Small recesses behind furniture are not destination areas. Require enough
    # room for an additional half-width of maneuvering around the standing point.
    standing = [part for part in regions if not part.buffer(-width / 2).is_empty]
    return {
        "status": "PASS" if len(standing) == 1 else "FAIL",
        "minimum_width_m": width,
        "connected_regions": len(regions),
        "standing_regions": len(standing),
        "clear_center_area_m2": round(sum(part.area for part in regions), 4),
    }
