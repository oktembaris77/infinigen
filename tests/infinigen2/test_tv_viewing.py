# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import math

import bpy
import numpy as np
import procfunc as pf
import pytest

from infinigen2.objects.sofa import SofaResult
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.room.sofa_setup import tv_setup_wall_rand
from infinigen2.scenes.room.tv_viewing import tv_view_score, viewing_blockers
from infinigen2.scenes.setup_utils import BareMeshResult, retry_place


def _box(size, position):
    obj = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().location = position
    return obj


@pytest.fixture
def viewing():
    seat = _box((0.8, 1.4, 0.8), (0, 0, 0.4))
    sofa = SofaResult(seat, pf.Vector((-0.2, -0.5, 0)), pf.Vector((-0.2, 0.5, 0)), 0)
    tv = _box((0.1, 1, 0.6), (2.0, 0, 1.0))
    tv.item().rotation_euler.z = math.pi
    bpy.context.view_layer.update()
    return sofa, tv


def test_view_with_clear_line_and_matching_orientation(viewing):
    sofa, tv = viewing
    blockers = viewing_blockers(sofa, ccol.collision_set([sofa.mesh, tv]), (tv,))
    assert tv_view_score(sofa, tv, 1.2, blockers) is not None
    tv.item().location.y = 0.6
    bpy.context.view_layer.update()
    off_axis = tv_view_score(sofa, tv, 1.2, blockers)
    tv.item().location.y = 0
    bpy.context.view_layer.update()
    centered = tv_view_score(sofa, tv, 1.2, blockers)
    assert centered is not None and off_axis is not None and centered > off_axis


@pytest.mark.parametrize("invalid", ["seat", "screen", "near", "far", "blocked"])
def test_reject_unusable_view(viewing, invalid):
    sofa, tv = viewing
    colliders = []
    if invalid == "seat":
        sofa.mesh.item().rotation_euler.z = math.pi
    elif invalid == "screen":
        tv.item().rotation_euler.z = 0
    elif invalid == "near":
        tv.item().location.x = 0.6
    elif invalid == "far":
        tv.item().location.x = 5
    elif invalid == "blocked":
        colliders.append(_box((0.2, 1, 2), (1, 0, 1)))
    blockers = ccol.collision_set(colliders)
    assert tv_view_score(sofa, tv, 1.2, blockers) is None


def test_no_optional_tv_when_no_sofas():
    assert (
        tv_setup_wall_rand(np.random.default_rng(0), [], ccol.collision_set([]), [])
        == []
    )


def test_retry_keeps_best_valid_pose():
    child = BareMeshResult(_box((1, 1, 1), (0, 0, 0)))
    positions = iter([1.0, 3.0, 2.0])

    def place(_, candidate):
        candidate.mesh.item().location.x = next(positions)
        bpy.context.view_layer.update()

    selected = retry_place(
        np.random.default_rng(0),
        child,
        ccol.collision_set([]),
        place,
        attempts=3,
        rank_fn=lambda obj: obj.item().location.x,
    )
    assert selected == child
    assert child.mesh.item().location.x == pytest.approx(3.0)
