# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import math

import procfunc as pf

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.office_validation import validate_office


def _box(size, location):
    obj = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().location = location
    return obj


def test_office_checks_monitor_orientation_and_support():
    floor = _box((6, 6, 0.1), (0, 0, -0.05))
    desk = _box((0.7, 1.3, 0.74), (0, 0, 0.37))
    chair = _box((0.45, 0.45, 0.85), (0.8, 0, 0.425))
    monitor = _box((0.12, 0.55, 0.4), (0, 0, 0.943))
    chair.item().rotation_euler.z = math.pi
    colliders = ccol.collision_set([floor, desk, chair, monitor])
    groups = {"floor": [floor], "desk": [desk], "chair": [chair], "monitor": [monitor]}
    assert validate_office(groups, colliders)["status"] == "PASS"
    monitor.item().rotation_euler.z = math.pi
    monitor.item().location.z += 0.2
    colliders = ccol.collision_set([floor, desk, chair, monitor])
    invalid = validate_office(groups, colliders)
    assert {c["rule"] for c in invalid["checks"] if c["status"] == "FAIL"} == {
        "monitor_has_desk_support",
        "monitor_faces_chair",
    }


def test_mixed_room_requires_both_zones():
    report = validate_office({"mixed_office": []}, ccol.collision_set([]))
    assert report["room_type"] == "mixed_office"
    assert report["status"] == "FAIL"
    assert any(
        c["rule"] == "required_living_zone" and c["status"] == "FAIL"
        for c in report["checks"]
    )
