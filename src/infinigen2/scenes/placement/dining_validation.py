# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from dataclasses import asdict
from math import cos, radians

import numpy as np
import procfunc as pf
import shapely
from shapely.affinity import translate
from shapely.ops import nearest_points

from infinigen2.scenes.placement.polygon_clearance import world_footprint
from infinigen2.scenes.placement.validation import LayoutCheck

PULLBACK_DISTANCE = 0.45


def _forward(chair):
    axis = np.asarray(chair.item().matrix_world)[:2, 0]
    return axis / np.linalg.norm(axis)


def chair_faces_table(chair, table) -> bool:
    seat = world_footprint(chair).centroid
    outline = world_footprint(table)
    target = (
        outline.centroid if outline.covers(seat) else nearest_points(seat, outline)[1]
    )
    direction = np.array([target.x - seat.x, target.y - seat.y])
    distance = np.linalg.norm(direction)
    return bool(
        0 < distance <= 2.5
        and _forward(chair) @ direction >= distance * cos(radians(50))
    )


def chair_pullback_clear(chair, room, obstacles) -> bool:
    seat = world_footprint(chair)
    dx, dy = -PULLBACK_DISTANCE * _forward(chair)
    swept = seat.union(translate(seat, xoff=dx, yoff=dy)).convex_hull
    if not room.buffer(0.01).covers(swept):
        return False
    added_space = swept.difference(seat)
    return not any(added_space.intersection(obj).area > 0.0001 for obj in obstacles)


def chair_pullback_keepout(chair):
    lo, hi = pf.ops.attr.bbox_min_max(chair, global_coords=False)
    midpoint = (lo + hi) / 2
    midpoint[0] = lo[0] - PULLBACK_DISTANCE / 2
    item = chair.item()
    reserve = pf.ops.primitives.mesh_cube(size=1.0)
    pf.ops.mesh.transform(
        reserve, scale=(PULLBACK_DISTANCE, hi[1] - lo[1], hi[2] - lo[2])
    )
    reserve.item().rotation_euler = item.matrix_world.to_euler()
    reserve.item().location = item.matrix_world @ pf.Vector(midpoint)
    reserve.item().name = "dining_chair_clearance"
    return reserve


def validate_diningroom(groups):
    checks = []

    def add(rule, passed, *objects):
        checks.append(
            LayoutCheck(
                rule, "PASS" if passed else "FAIL", [obj.item().name for obj in objects]
            )
        )

    tables = groups.get("dining_table", [])
    chairs = groups.get("dining_chair", [])
    add("required_dining_table", bool(tables), *tables)
    add("required_dining_chairs", len(chairs) >= 2, *chairs)
    if groups.get("floor"):
        lo, hi = pf.ops.attr.bbox_min_max(groups["floor"][0], global_coords=True)
        room = shapely.box(*lo[:2], *hi[:2])
        floor_objects = {
            obj.item(): world_footprint(obj)
            for category in (
                "dining_table",
                "dining_chair",
                "dining_storage",
                "door_clearance",
                "floor_decoration",
            )
            for obj in groups.get(category, [])
        }
        for chair in chairs:
            associated = [table for table in tables if chair_faces_table(chair, table)]
            add("chair_faces_table", bool(associated), chair, *associated)
            ignore = {chair.item(), *(obj.item() for obj in associated)}
            obstacles = [
                footprint
                for obj, footprint in floor_objects.items()
                if obj not in ignore
            ]
            add(
                "chair_pullback_clear",
                chair_pullback_clear(chair, room, obstacles),
                chair,
            )
    return {
        "room_type": "diningroom",
        "status": "FAIL" if any(check.status == "FAIL" for check in checks) else "PASS",
        "checks": [asdict(check) for check in checks],
    }
