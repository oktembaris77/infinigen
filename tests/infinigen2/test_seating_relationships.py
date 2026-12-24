# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import math

import bpy
import procfunc as pf

from infinigen2.scenes.room.seating_relationships import (
    coffee_table_centered_on_rug,
    coffee_table_reachable,
    rug_in_front,
    side_table_reachable,
)


def _box(size, position):
    obj = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().location = position
    return obj


def test_coffee_table_front_and_reach_use_sofa_orientation():
    sofa = _box((1, 2, 1), (0, 0, 0.5))
    sofa.item().rotation_euler.z = math.pi / 2
    table = _box((0.6, 0.6, 0.4), (0, 1.25, 0.2))
    bpy.context.view_layer.update()
    assert coffee_table_reachable(sofa, table)
    table.item().location.y = -1.25
    bpy.context.view_layer.update()
    assert not coffee_table_reachable(sofa, table)
    table.item().location.y = 2
    bpy.context.view_layer.update()
    assert not coffee_table_reachable(sofa, table)


def test_side_table_must_be_at_a_reachable_sofa_side():
    sofa = _box((1, 2, 1), (0, 0, 0.5))
    table = _box((0.5, 0.5, 0.5), (0.15, 1.4, 0.25))
    bpy.context.view_layer.update()
    assert side_table_reachable(sofa, table)
    table.item().location.y += 0.2
    bpy.context.view_layer.update()
    assert not side_table_reachable(sofa, table)


def test_rug_front_overlap_and_coffee_table_center():
    sofa = _box((1, 2, 1), (0, 0, 0.5))
    rug = _box((1.5, 2.5, 0.02), (1.5, 0, 0.01))
    table = _box((0.5, 0.5, 0.4), (1.65, 0.1, 0.2))
    bpy.context.view_layer.update()
    assert rug_in_front(sofa, rug)
    assert coffee_table_centered_on_rug(table, rug)
    table.item().location.x += 0.3
    bpy.context.view_layer.update()
    assert not coffee_table_centered_on_rug(table, rug)
    rug.item().location.x = -1.5
    bpy.context.view_layer.update()
    assert not rug_in_front(sofa, rug)
