# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import math

import bpy
import procfunc as pf

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.bedroom_validation import validate_bedroom
from infinigen2.scenes.room.bedroom_access import (
    bed_head_at_wall,
    nightstand_at_head,
    wardrobe_front_clear,
)


def _box(size, location):
    obj = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().location = location
    return obj


def test_headboard_touches_correct_wall_side():
    bed = _box((2.0, 1.1, 0.5), (1.1, 0, 0.25))
    wall = _box((0.1, 5, 3), (0, 0, 1.5))
    walls = ccol.collision_set([wall])
    assert bed_head_at_wall(bed, walls)
    bed.item().rotation_euler.z = math.pi
    bpy.context.view_layer.update()
    assert not bed_head_at_wall(bed, walls)


def test_bedside_table_belongs_near_the_head():
    bed = _box((2.0, 1.1, 0.5), (1.1, 0, 0.25))
    stand = _box((0.4, 0.4, 0.5), (0.45, 0.8, 0.25))
    bpy.context.view_layer.update()
    assert nightstand_at_head(bed, stand)
    stand.item().location.x = 1.8
    bpy.context.view_layer.update()
    assert not nightstand_at_head(bed, stand)


def test_wardrobe_front_rejects_a_blocking_object():
    wardrobe = _box((0.5, 1, 1.5), (0, 0, 0.75))
    blocker = _box((0.4, 0.7, 0.7), (0.5, 0, 0.35))
    assert wardrobe_front_clear(wardrobe, ccol.collision_set([]))
    assert not wardrobe_front_clear(wardrobe, ccol.collision_set([blocker]))


def test_required_bed_and_optional_nightstand_are_reported():
    result = validate_bedroom({"bedroom_furniture": [], "bed": []}, None, None, ())
    assert result["status"] == "FAIL"
    assert result["room_type"] == "bedroom"
    states = {check["rule"]: check["status"] for check in result["checks"]}
    assert states["required_bed"] == "FAIL"
    assert states["nightstand_at_head"] == states["wardrobe_access"] == "N/A"
