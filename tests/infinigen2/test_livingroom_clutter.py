# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import argparse

import numpy as np
import procfunc as pf
import pytest

from infinigen2 import generate
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.validation import _decoration_support_checks
from infinigen2.scenes.room import room


@pytest.mark.parametrize("value", ["-1", "101"])
def test_clutter_level_rejects_out_of_range_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        generate._parse_clutter_level(value)


def test_zero_level_keeps_room_objects_without_creating_a_pool(monkeypatch):
    pillow = pf.ops.primitives.mesh_cube(size=1)
    colliders = ccol.collision_set([])

    def unexpected(_):
        pytest.fail("Clutter templates should not be created at level 0")

    monkeypatch.setattr(room, "decoration_collection_real_rand", unexpected)
    result = room._decorate_hard_surface_clutter(
        np.random.default_rng(0), [pillow], colliders, [], [], [], 0
    )
    assert result.all_objects == [pillow]
    assert result.colliders is colliders


def test_clutter_uses_hard_surfaces_and_scales_density(monkeypatch):
    table, sofa, rug = [pf.ops.primitives.mesh_cube(size=1) for _ in range(3)]
    colliders = ccol.collision_set([])
    monkeypatch.setattr(room, "decoration_collection_real_rand", lambda _: [])
    calls = []

    def scatter(_, targets, colliders, **kwargs):
        calls.append((targets, kwargs["density_scale"], kwargs["require_support"]))
        return [], colliders

    monkeypatch.setattr(room, "scatter_small_objects_on_containers", scatter)
    monkeypatch.setattr(room, "scatter_small_objects_on_support_tops", scatter)
    room._decorate_hard_surface_clutter(
        np.random.default_rng(0),
        [table, sofa, rug],
        colliders,
        [table, sofa],
        [table, rug],
        [sofa, rug],
        75,
    )
    assert calls == [([table], 0.75, True), ([table], 0.75, True)]


def test_independent_support_check_rejects_floating_clutter_and_seating():
    support = pf.ops.primitives.mesh_cube(size=1)
    support.item().name = "support"
    obj = pf.ops.primitives.mesh_cube(size=0.2)
    obj.item()["infinigen_support_name"] = "support"
    colliders = ccol.collision_set([support])
    groups = {"small_clutter": [obj]}
    obj.item().location.z = 0.61
    assert _decoration_support_checks(groups, colliders)[0].status == "PASS"
    obj.item().location.z = 0.8
    assert _decoration_support_checks(groups, colliders)[0].status == "FAIL"
    obj.item().location.z = 0.61
    assert (
        _decoration_support_checks({**groups, "sofa": [support]}, colliders)[0].status
        == "FAIL"
    )


def test_support_reference_uses_scene_instance_identity():
    support = pf.ops.primitives.mesh_cube(size=1)
    obj = pf.ops.primitives.mesh_cube(size=0.2)
    obj.item()["infinigen_support_name"] = support.item().name
    records = generate._record_scene_object_identity({"objects": [support, obj]})
    by_name = {record["object_name"]: record for record in records}
    support_id = by_name[support.item().name]["instance_id"]
    assert by_name[obj.item().name]["support_instance_id"] == support_id
    assert obj.item()["infinigen_support_instance_id"] == support_id
