# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from dataclasses import asdict

import numpy as np
import procfunc as pf
import shapely

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.dining_validation import chair_faces_table
from infinigen2.scenes.placement.polygon_clearance import footprint_inside
from infinigen2.scenes.placement.validation import LayoutCheck, center_supported


def monitor_faces_chair(monitor, chair):
    screen = np.asarray(monitor.item().matrix_world, dtype=float)
    seat = np.asarray(chair.item().matrix_world.translation, dtype=float)
    direction = seat[:2] - screen[:2, 3]
    front = screen[:2, 0]
    return bool(
        front @ direction > 0.7 * np.linalg.norm(front) * np.linalg.norm(direction)
    )


def validate_office(groups, colliders):
    checks = []

    def add(rule, ok, *objects):
        checks.append(
            LayoutCheck(
                rule, "PASS" if ok else "FAIL", [obj.item().name for obj in objects]
            )
        )

    desks, chairs, monitors = (
        groups.get(key, []) for key in ("desk", "chair", "monitor")
    )
    for code, objects in (
        ("desk", desks),
        ("office_chair", chairs),
        ("office_monitor", monitors),
    ):
        add(f"required_{code}", bool(objects), *objects)
    if "mixed_office" in groups:
        sofas = groups.get("sofa", [])
        add("required_living_zone", bool(sofas), *sofas)

    if groups.get("floor"):
        lo, hi = pf.ops.attr.bbox_min_max(groups["floor"][0], global_coords=True)
        region = shapely.box(*lo[:2], *hi[:2])
        for obj in desks + chairs + monitors:
            add("office_inside_floor", footprint_inside(region, obj), obj)
    for chair in chairs:
        add(
            "chair_faces_desk",
            any(chair_faces_table(chair, desk) for desk in desks),
            chair,
        )
    support = ccol.collision_set(desks, cache=colliders)
    for monitor in monitors:
        add("monitor_has_desk_support", center_supported(monitor, support), monitor)
        add(
            "monitor_faces_chair",
            any(monitor_faces_chair(monitor, chair) for chair in chairs),
            monitor,
        )
    return {
        "room_type": "mixed_office" if "mixed_office" in groups else "office",
        "status": "FAIL" if any(check.status == "FAIL" for check in checks) else "PASS",
        "checks": [asdict(check) for check in checks],
    }
