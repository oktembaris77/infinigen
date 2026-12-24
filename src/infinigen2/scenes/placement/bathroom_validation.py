# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from dataclasses import asdict

import numpy as np
import procfunc as pf
import shapely

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.polygon_clearance import footprint_inside
from infinigen2.scenes.placement.validation import LayoutCheck
from infinigen2.scenes.room.bathroom_setup import bathroom_fixture_front_clear


def bathtub_side_clear(bathtub, room, obstacles):
    lo, hi = pf.ops.attr.bbox_min_max(bathtub, global_coords=False)
    axis = int(np.argmin((hi - lo)[:2]))
    base = bathtub.item().matrix_world
    for edge, sign in ((lo, -1), (hi, 1)):
        center = (lo + hi) / 2
        center[axis] = edge[axis] + sign * 0.30
        center_world = base @ pf.Vector(center)
        if not room.covers(shapely.Point(*center_world.xy).buffer(0.249)):
            continue
        transform = np.asarray(base, dtype=float).copy()
        transform[:3, 3] = (center_world.x, center_world.y, 0.81)
        if not ccol.box_intersection_test(obstacles, transform, (0.5, 0.5, 1.6)):
            return True
    return False


def validate_bathroom(groups, colliders, *, require_wet_area=False):
    checks = []

    def add(rule, ok, objects):
        checks.append(
            LayoutCheck(
                rule, "PASS" if ok else "FAIL", [obj.item().name for obj in objects]
            )
        )

    fixtures = ("bathroom_sink", "toilet", "bathtub", "shower")
    if require_wet_area:
        wet = groups.get("bathtub", []) + groups.get("shower", [])
        add("required_wet_area", bool(wet), wet)
    lo, hi = pf.ops.attr.bbox_min_max(groups["floor"][0], global_coords=True)
    region = shapely.box(*lo[:2], *hi[:2])
    helpers = {obj.item() for obj in groups.get("door_clearance", [])}
    for key in fixtures:
        objects = groups.get(key, [])
        if key in ("bathroom_sink", "toilet"):
            add(f"required_{key}", bool(objects), objects)
        elif not objects:
            checks.append(LayoutCheck(f"{key}_access", "N/A", []))
        for obj in objects:
            add(f"{key}_inside_wet_room", footprint_inside(region, obj), [obj])
            obstacles = ccol.collision_set(
                [
                    other
                    for other in colliders.objs
                    if other.item() != obj.item() and other.item() not in helpers
                ],
                cache=colliders,
            )
            access = (
                bathtub_side_clear(obj, region, obstacles)
                if key == "bathtub"
                else bathroom_fixture_front_clear(obj, obstacles)
            )
            add(f"{key}_access", access, [obj])
    return {
        "room_type": "bathroom",
        "status": "FAIL" if any(check.status == "FAIL" for check in checks) else "PASS",
        "checks": [asdict(check) for check in checks],
    }
