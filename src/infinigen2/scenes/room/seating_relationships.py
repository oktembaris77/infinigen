# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import numpy as np
import procfunc as pf
import shapely

RELATION_TOLERANCE = 0.025
MAX_SIDE_TABLE_GAP = 0.25 + RELATION_TOLERANCE
MAX_COFFEE_TABLE_REACH = 0.95


def _in_sofa_space(sofa: pf.MeshObject, obj: pf.MeshObject) -> shapely.Polygon:
    corners = pf.ops.attr.bbox_corners(obj, global_coords=True)
    inverse = np.asarray(sofa.item().matrix_world.inverted(), dtype=float)
    local = corners @ inverse[:3, :3].T + inverse[:3, 3]
    return shapely.MultiPoint(local[:, :2]).convex_hull


def side_table_reachable(sofa: pf.MeshObject, table: pf.MeshObject) -> bool:
    x0, y0, x1, y1 = _in_sofa_space(sofa, sofa).bounds
    table_outline = _in_sofa_space(sofa, table)
    left = shapely.box(x0, y1 - RELATION_TOLERANCE, x1, y1 + MAX_SIDE_TABLE_GAP)
    right = shapely.box(x0, y0 - MAX_SIDE_TABLE_GAP, x1, y0 + RELATION_TOLERANCE)
    return any(table_outline.intersection(side).area > 0 for side in (left, right))


def coffee_table_reachable(sofa: pf.MeshObject, table: pf.MeshObject) -> bool:
    seat = _in_sofa_space(sofa, sofa)
    table_outline = _in_sofa_space(sofa, table)
    _, y0, x1, y1 = seat.bounds
    front = shapely.box(x1 - RELATION_TOLERANCE, y0, x1 + MAX_COFFEE_TABLE_REACH, y1)
    return table_outline.centroid.x >= x1 and table_outline.intersection(front).area > 0


def rug_in_front(sofa: pf.MeshObject, rug: pf.MeshObject) -> bool:
    _, y0, x1, y1 = _in_sofa_space(sofa, sofa).bounds
    front = shapely.box(x1, y0, x1 + MAX_COFFEE_TABLE_REACH, y1)
    return _in_sofa_space(sofa, rug).intersection(front).area > 0


def coffee_table_centered_on_rug(table: pf.MeshObject, rug: pf.MeshObject) -> bool:
    table_bounds = pf.ops.attr.bbox_min_max(table, global_coords=True)
    rug_bounds = pf.ops.attr.bbox_min_max(rug, global_coords=True)
    table_center = (table_bounds[0][:2] + table_bounds[1][:2]) / 2
    rug_center = (rug_bounds[0][:2] + rug_bounds[1][:2]) / 2
    # Existing centered placement independently jitters x and y by up to 0.2 m.
    return bool(np.all(np.abs(table_center - rug_center) <= 0.2 + RELATION_TOLERANCE))
