# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import procfunc as pf

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.bathroom_validation import validate_bathroom


def _box(size, position):
    obj = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().location = position
    return obj


def test_bathroom_access_and_wet_room_boundary():
    floor = _box((5, 5, 0.1), (0, 0, -0.05))
    sink = _box((0.5, 0.8, 0.85), (-1.75, -1.5, 0.425))
    toilet = _box((0.55, 0.45, 0.6), (-1.75, 0, 0.3))
    bath = _box((0.65, 1.30, 0.45), (-1.75, 1.5, 0.225))
    groups = {
        "floor": [floor],
        "bathroom_sink": [sink],
        "toilet": [toilet],
        "bathtub": [bath],
    }
    fixtures = [floor, sink, toilet, bath]
    assert validate_bathroom(groups, ccol.collision_set(fixtures))["status"] == "PASS"

    blocker = _box((0.3, 0.4, 0.8), (-1.2, 1.5, 0.4))
    opposite = _box((0.30, 0.40, 0.8), (-2.30, 1.5, 0.4))
    blocked = validate_bathroom(
        groups, ccol.collision_set([*fixtures, blocker, opposite])
    )
    assert any(
        c["rule"] == "bathtub_access" and c["status"] == "FAIL"
        for c in blocked["checks"]
    )

    toilet.item().location.x = -3
    displaced = validate_bathroom(groups, ccol.collision_set(fixtures))
    assert any(
        c["rule"] == "toilet_inside_wet_room" and c["status"] == "FAIL"
        for c in displaced["checks"]
    )


def test_bathroom_requires_a_sink_and_toilet():
    floor = _box((5, 5, 0.1), (0, 0, -0.05))
    result = validate_bathroom({"floor": [floor]}, ccol.collision_set([floor]))
    assert result["status"] == "FAIL"
    assert {c["rule"]: c["status"] for c in result["checks"]} == {
        "required_bathroom_sink": "FAIL",
        "required_toilet": "FAIL",
        "bathtub_access": "N/A",
        "shower_access": "N/A",
    }
