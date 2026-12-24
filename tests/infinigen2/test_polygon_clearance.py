# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import math

import bpy
import procfunc as pf
import pytest
import shapely

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.polygon_clearance import (
    audit_polygon_passage,
    passage_regions,
)
from infinigen2.scenes.placement.validation import footprint_inside, validate_livingroom


def _box(size, location):
    obj = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().location = location
    return obj


def test_narrow_throat_disconnects_standing_areas():
    room = shapely.union_all(
        [shapely.box(0, 0, 3, 3), shapely.box(3, 1.3, 5, 1.7), shapely.box(5, 0, 8, 3)]
    )
    assert audit_polygon_passage(room, [], 0.35)["status"] == "PASS"
    failed = audit_polygon_passage(room, [], 0.60)
    assert failed["status"] == "FAIL"
    assert failed["standing_regions"] == 2


def test_obstacle_blocks_a_concave_room_passage():
    room = shapely.union_all([shapely.box(0, 0, 2, 5), shapely.box(2, 0, 6, 2)])
    assert len(passage_regions(room, [])) == 1
    blocker = shapely.box(2.1, 0.15, 2.5, 1.5)
    assert audit_polygon_passage(room, [blocker])["status"] == "FAIL"


def test_tiny_recess_does_not_count_as_destination():
    room = shapely.box(0, 0, 6, 4)
    obstacle = shapely.box(1, 3.0, 5, 3.35)
    assert audit_polygon_passage(room, [obstacle])["status"] == "PASS"


def test_invalid_passage_width():
    with pytest.raises(ValueError, match="finite and positive"):
        passage_regions(shapely.box(0, 0, 1, 1), [], 0)


def test_rotated_footprint_cannot_cross_a_concave_corner():
    outline = ((0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6))
    region = shapely.Polygon(outline)
    obj = _box((1.2, 0.8, 0.6), (1.8, 1.85, 0.3))
    obj.item().rotation_euler.z = math.pi / 4
    floor = _box((6, 6, 0.1), (3, 3, -0.05))
    bpy.context.view_layer.update()
    assert region.contains(shapely.Point(*obj.item().location.xy))
    assert not footprint_inside(region, obj)
    groups = {"floor": [floor], "furniture": [obj]}
    result = validate_livingroom(groups, ccol.collision_set([floor, obj]), (outline,))
    assert result["status"] == "FAIL"
    assert any(
        check["rule"] == "inside_floor_outline" and check["status"] == "FAIL"
        for check in result["checks"]
    )
    obj.item().location.x = 1
    bpy.context.view_layer.update()
    assert footprint_inside(region, obj)
