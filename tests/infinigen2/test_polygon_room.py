# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import numpy as np
import procfunc as pf
import pytest
import shapely

from infinigen2.scenes.house.floor_mesh import house_floor_profile_to_planes
from infinigen2.scenes.house.floor_plan import house_room_polygon, single_room_profile
from infinigen2.scenes.house.room_outline import ROOM_SHAPES, room_outline


def _projected_mesh(obj):
    mesh = obj.item().data
    mesh.calc_loop_triangles()
    vertices = pf.ops.attr.vertex_positions(obj, global_coords=False)
    return shapely.union_all(
        [
            shapely.Polygon(vertices[list(face.vertices), :2])
            for face in mesh.loop_triangles
        ]
    )


@pytest.mark.parametrize("name", ROOM_SHAPES)
def test_polygon_base_mesh_matches_outline_and_walls(name):
    outline = room_outline(name, 6, 4)
    expected = house_room_polygon(outline)
    assert expected.exterior.is_ccw
    profile = single_room_profile(outline, 0.1)
    geometry = house_floor_profile_to_planes(
        profile.room_boundaries, profile.walls, height=3
    )
    assert len(geometry.floors) == len(geometry.ceilings) == 1
    assert not geometry.planes_interior
    assert len(geometry.planes_exterior) == len(outline[0])
    finished = house_room_polygon(profile.room_boundaries[0])
    for mesh, z, normal in (
        (geometry.floors[0], -0.005, 1),
        (geometry.ceilings[0], 3.005, -1),
    ):
        assert _projected_mesh(mesh).symmetric_difference(expected).area < 1e-5
        vertices = pf.ops.attr.vertex_positions(mesh, global_coords=False)
        np.testing.assert_allclose(vertices[:, 2], z, atol=1e-6)
        assert all(face.normal.z * normal > 0.99 for face in mesh.item().data.polygons)

    segments = [
        shapely.LineString((wall.start, wall.end)) for wall in geometry.planes_exterior
    ]
    wall_perimeter = shapely.union_all(segments)
    assert wall_perimeter.hausdorff_distance(finished.boundary) < 1e-6
    assert wall_perimeter.length == pytest.approx(finished.length)
    for wall in geometry.planes_exterior:
        start, end = np.asarray(wall.start), np.asarray(wall.end)
        direction = (end - start) / wall.length
        interior_sample = (start + end) / 2 + 0.01 * np.array(
            [-direction[1], direction[0]]
        )
        assert finished.contains(shapely.Point(interior_sample))


def test_square_scales_both_sides_to_the_same_size():
    shape = house_room_polygon(room_outline("square", 8, 2))
    assert shape.bounds == pytest.approx((0, 0, 4, 4))


def test_invalid_polygon_outline_is_rejected():
    with pytest.raises(ValueError, match="valid room polygon"):
        single_room_profile((((0, 0), (1, 1), (0, 1), (1, 0)),), 0.1)
