# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import math

import numpy as np
import procfunc as pf

from infinigen2.objects.sofa import SofaResult
from infinigen2.scenes.placement import collision as ccol

MAX_SEAT_ANGLE = math.radians(50)
MAX_SCREEN_ANGLE = math.radians(45)
MIN_DISTANCE_DIAGONALS = 0.8
MAX_DISTANCE_DIAGONALS = 3.2


def _front_xy(transform) -> np.ndarray:
    # Both the sofa and the display face local +X.
    front = np.asarray(transform, dtype=float)[:2, 0]
    return front / np.linalg.norm(front)


def tv_view_score(
    sofa: SofaResult,
    tv: pf.MeshObject,
    screen_diagonal: float,
    blockers: ccol.CollisionSet,
) -> float | None:
    """Score a valid view, preferring head-on alignment and a moderate distance."""
    seat_transform = sofa.mesh.item().matrix_world
    screen_transform = tv.item().matrix_world
    seat_back = (
        pf.Vector(sofa.back_seat_line_start) + pf.Vector(sofa.back_seat_line_end)
    ) / 2
    eye = np.asarray(seat_transform @ (seat_back + pf.Vector((0.22, 0.0, 0.65))))
    lo, hi = pf.ops.attr.bbox_min_max(tv, global_coords=False)
    screen_height = lo[2] + 0.62 * (hi[2] - lo[2])
    screen = np.asarray(screen_transform @ pf.Vector((0.0, 0.0, screen_height)))

    delta = screen - eye
    distance = float(np.linalg.norm(delta))
    distance_ratio = distance / screen_diagonal
    if not MIN_DISTANCE_DIAGONALS <= distance_ratio <= MAX_DISTANCE_DIAGONALS:
        return None
    horizontal = float(np.linalg.norm(delta[:2]))
    if horizontal == 0.0:
        return None
    direction = delta[:2] / horizontal
    seat_alignment = float(np.dot(_front_xy(seat_transform), direction))
    screen_alignment = float(np.dot(_front_xy(screen_transform), -direction))
    if seat_alignment < math.cos(MAX_SEAT_ANGLE) or screen_alignment < math.cos(
        MAX_SCREEN_ANGLE
    ):
        return None

    hits, _, _ = ccol.raycast(blockers, eye[None, :], (delta / distance)[None, :])
    if len(hits) and float(np.linalg.norm(hits[0] - eye)) < distance - 0.005:
        return None
    return seat_alignment + screen_alignment - 0.2 * abs(distance_ratio - 1.7)


def viewing_blockers(
    sofa: SofaResult,
    colliders: ccol.CollisionSet,
    excluded: tuple[pf.MeshObject, ...],
) -> ccol.CollisionSet:
    seat = sofa.mesh.item()
    ignored = {seat, *seat.children_recursive, *(obj.item() for obj in excluded)}
    return ccol.collision_set(
        [obj for obj in colliders.objs if obj.item() not in ignored], cache=colliders
    )


def audit_tv_viewing(
    sofas: list[SofaResult],
    tv: pf.MeshObject,
    diagonal: float,
    colliders: ccol.CollisionSet,
    clearance_helpers: tuple[pf.MeshObject, ...],
    include_score: bool,
) -> dict:
    viewers = []
    scores = []
    for sofa in sofas:
        blockers = viewing_blockers(sofa, colliders, (*clearance_helpers, tv))
        score = tv_view_score(sofa, tv, diagonal, blockers)
        if score is not None:
            viewers.append(sofa.mesh.item().name)
            scores.append(score)
    check = {
        "tv": tv.item().name,
        "viewers": viewers,
        "status": "PASS" if viewers else "FAIL",
    }
    if include_score and scores:
        check["preference_score"] = max(scores) / 2
    return check
