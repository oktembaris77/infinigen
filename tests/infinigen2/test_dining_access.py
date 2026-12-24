# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import math

import bpy
import procfunc as pf
import shapely

from infinigen2.scenes.placement.dining_validation import (
    chair_faces_table,
    chair_pullback_clear,
    chair_pullback_keepout,
)


def _box(size, position):
    obj = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().location = position
    return obj


def test_chair_facing_and_backward_clearance():
    table = _box((0.9, 2.0, 0.8), (0, 0, 0.4))
    chair = _box((0.5, 0.5, 1), (-0.8, 0.65, 0.5))
    bpy.context.view_layer.update()
    assert chair_faces_table(chair, table)
    room = shapely.box(-2, -2, 2, 2)
    assert chair_pullback_clear(chair, room, [])
    obstruction = shapely.box(-1.5, 0.55, -1.08, 0.75)
    assert not chair_pullback_clear(chair, room, [obstruction])
    assert not chair_pullback_clear(chair, shapely.box(-1.3, -2, 2, 2), [])
    chair.item().rotation_euler.z = math.pi
    bpy.context.view_layer.update()
    assert not chair_faces_table(chair, table)


def test_chair_keepout_is_behind_the_seat():
    chair = _box((0.5, 0.5, 1), (0, 0, 0.5))
    chair.item().rotation_euler.z = math.pi / 2
    bpy.context.view_layer.update()
    reserve = chair_pullback_keepout(chair)
    bpy.context.view_layer.update()
    lo, hi = pf.ops.attr.bbox_min_max(reserve, global_coords=True)
    assert hi[1] < -0.249
    assert lo[1] < -0.69
