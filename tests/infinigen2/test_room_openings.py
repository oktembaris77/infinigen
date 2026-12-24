# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import numpy as np
import procfunc as pf
import pytest
import shapely

from infinigen2.scenes.house.openings import OpeningSpec, parse_openings
from infinigen2.scenes.placement.polygon_clearance import (
    entrance_reachable,
    passage_regions,
)
from infinigen2.scenes.room.room import room_unfurnished_rand


@pytest.mark.parametrize(
    "spec",
    [
        {"kind": "door", "wall": True, "width": 0.9, "height": 2},
        {"kind": "door", "wall": 0, "width": 0.4, "height": 2},
        {"kind": "door", "wall": 0, "width": 0.9, "height": 2, "angle": 180},
        {"kind": "window", "wall": 0, "width": 1, "height": 1, "position": -0.1},
        {"kind": "window", "wall": 0, "width": 1, "height": 1, "locked": "true"},
        {"kind": "window", "wall": 0, "width": float("inf"), "height": 1},
    ],
)
def test_invalid_opening_specs_are_rejected(spec):
    with pytest.raises(ValueError):
        parse_openings([spec])


def test_no_overflow_or_duplicate_wall_opening():
    spec = OpeningSpec("door", 0, 0.9, 2, position=0.1)
    with pytest.raises(ValueError, match="end clearance"):
        spec.check_fit(3, 3)
    with pytest.raises(ValueError, match="usable wall height"):
        OpeningSpec("window", 0, 0.9, 1, sill=2).check_fit(3, 3)
    with pytest.raises(ValueError, match="one explicit"):
        parse_openings([{"kind": "door", "wall": 0, "width": 0.9, "height": 2}] * 2)


def test_opening_locks_and_size_persist_across_layout_seeds():
    specs = (
        OpeningSpec("door", 0, 0.9, 2, position=0.42, angle=-45),
        OpeningSpec("window", 2, 1.2, 0.8, position=0.62, sill=1.0, locked=False),
    )
    positions = []
    for seed in (0, 3):
        pf.ops.object.clear_scene()
        room = room_unfurnished_rand(
            np.random.default_rng(seed),
            dimensions=pf.Vector((6.0, 5.0, 3.0)),
            room_shape="rectangle",
            opening_specs=specs,
        )
        by_wall = {record["wall"]: record for record in room.configured_openings}
        assert set(by_wall) == {0, 2}
        positions.append([by_wall[wall]["position_xy"] for wall in (0, 2)])
        meshes = {obj.item().name: obj.item() for obj in room.all_objects}
        for spec in specs:
            actual = by_wall[spec.wall]
            assert actual["width"] == spec.width and actual["height"] == spec.height
            assert actual["angle"] == spec.angle
            obj = meshes[actual["object_name"]]
            assert bool(obj["infinigen_opening_locked"]) == spec.locked
            assert all(bool(lock) == spec.locked for lock in obj.lock_location)
            assert all(bool(lock) == spec.locked for lock in obj.lock_rotation)
    np.testing.assert_allclose(positions[0], positions[1])


def test_entrance_must_join_the_usable_inside_region():
    room = shapely.box(0, 0, 5, 4)
    assert entrance_reachable(passage_regions(room, []), (0, 2), (1, 0))
    blocker = shapely.box(0.1, 1.6, 1.2, 2.4)
    assert not entrance_reachable(passage_regions(room, [blocker]), (0, 2), (1, 0))
