# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import numpy as np
import procfunc as pf
import shapely

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.polygon_clearance import footprint_inside
from infinigen2.scenes.room.bathroom_setup import (
    bathroom_fixture_clearance,
    bathroom_fixture_front_clear,
)
from infinigen2.scenes.setup_utils import back_face_grounded

WARDROBE_APPROACH_WIDTH = 0.6
WARDROBE_APPROACH_HEIGHT = 1.5


def nightstand_at_head(bed: pf.MeshObject, stand: pf.MeshObject) -> bool:
    """A nightstand belongs alongside the head half of the bed, facing the same way."""
    inverse = np.asarray(bed.item().matrix_world.inverted(), dtype=float)
    stand_corners = pf.ops.attr.bbox_corners(stand, global_coords=True)
    local = stand_corners @ inverse[:3, :3].T + inverse[:3, 3]
    shape = shapely.MultiPoint(local[:, :2]).convex_hull
    lo, hi = pf.ops.attr.bbox_min_max(bed, global_coords=False)
    head_end = (lo[0] + hi[0]) / 2
    approaches = [
        shapely.box(lo[0] - 0.25, lo[1] - 0.17, head_end, lo[1] + 0.02),
        shapely.box(lo[0] - 0.25, hi[1] - 0.02, head_end, hi[1] + 0.17),
    ]
    stand_transform = np.asarray(stand.item().matrix_world, dtype=float)
    front = (inverse @ stand_transform)[0, 0]
    return front > 0.9 and any(shape.intersection(a).area > 0 for a in approaches)


def bed_head_at_wall(bed: pf.MeshObject, walls: ccol.CollisionSet) -> bool:
    return back_face_grounded(bed, walls, margin=0.2, eps=0.015)


def wardrobe_front_clear(wardrobe: pf.MeshObject, obstacles: ccol.CollisionSet) -> bool:
    return bathroom_fixture_front_clear(
        wardrobe,
        obstacles,
        probe_size=WARDROBE_APPROACH_WIDTH,
        probe_height=WARDROBE_APPROACH_HEIGHT,
    )


def wardrobe_clearance(wardrobe: pf.MeshObject) -> pf.MeshObject:
    zone = bathroom_fixture_clearance(
        wardrobe,
        probe_size=WARDROBE_APPROACH_WIDTH,
        probe_height=WARDROBE_APPROACH_HEIGHT,
    )
    zone.item().name = "wardrobe_clearance"
    return zone


def bedroom_storage_acceptor(region, obstacles: ccol.CollisionSet):
    def accept(candidate: pf.MeshObject, accepted: list[pf.MeshObject]) -> bool:
        if not footprint_inside(region, candidate):
            return False
        others = [*obstacles.objs, *accepted]
        available = ccol.collision_set(others, cache=obstacles)
        if not wardrobe_front_clear(candidate, available):
            return False
        return all(
            wardrobe_front_clear(
                existing,
                ccol.collision_set(
                    [
                        candidate,
                        *[obj for obj in others if obj.item() != existing.item()],
                    ],
                    cache=available,
                ),
            )
            for existing in accepted
        )

    return accept
