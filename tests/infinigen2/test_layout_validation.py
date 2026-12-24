# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import json
import sys

import bpy
import procfunc as pf
import pytest
from shapely.geometry import Polygon

from infinigen2 import generate
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.validation import footprint_inside, validate_livingroom


def _box(name, size, location):
    obj = pf.ops.primitives.mesh_cube(size=1.0)
    pf.ops.mesh.transform(obj, scale=size)
    obj.item().name = name
    obj.item().location = location
    return obj


@pytest.fixture
def livingroom():
    floor = _box("floor", (6, 6, 0.1), (0, 0, -0.05))
    wall = _box("wall", (0.1, 6, 3), (-2.95, 0, 1.5))
    stand = _box("stand", (1.0, 0.6, 0.5), (-1, 1, 0.25))
    seat = _box("seat", (1, 1, 1), (1, 1, 0.5))
    tv = _box("tv", (1.0, 0.4, 0.4), (0, 0, 0.452))
    tv.item().parent = stand.item()
    doorway = _box("door clearance", (1, 1, 2), (2, -2, 1))
    bpy.context.view_layer.update()
    groups = {
        "floor": [floor],
        "wall": [wall],
        "furniture": [stand, seat, tv],
        "tv": [tv],
        "tv_stand": [stand],
        "door_clearance": [doorway],
    }
    return groups, ccol.collision_set([floor, wall, stand, seat, tv, doorway]), seat, tv


def test_valid_livingroom(livingroom):
    groups, colliders, _, _ = livingroom
    report = validate_livingroom(groups, colliders)
    assert report["status"] == "PASS"
    assert {c["rule"] for c in report["checks"] if c["status"] != "N/A"} == {
        "inside_floor_outline",
        "floor_support",
        "wall_intersection",
        "furniture_intersection",
        "tv_support",
        "door_clearance",
    }
    applicable = [c for c in report["checks"] if c["status"] != "N/A"]
    assert all(c["status"] == "PASS" for c in applicable)


@pytest.mark.parametrize(
    ("location", "failing_rule"),
    [
        ((2.75, 1, 0.5), "inside_floor_outline"),
        ((1, 1, 0.7), "floor_support"),
        ((-2.6, 1, 0.5), "wall_intersection"),
        ((-1.6, 1, 0.5), "furniture_intersection"),
        ((2.4, -2, 0.5), "door_clearance"),
    ],
)
def test_invalid_furniture(livingroom, location, failing_rule):
    groups, colliders, seat, _ = livingroom
    seat.item().location = location
    bpy.context.view_layer.update()
    report = validate_livingroom(groups, colliders)
    assert report["status"] == "FAIL"
    assert failing_rule in {
        c["rule"] for c in report["checks"] if c["status"] == "FAIL"
    }


def test_unsupported_tv(livingroom):
    groups, colliders, _, tv = livingroom
    tv.item().location.z += 0.2
    bpy.context.view_layer.update()
    report = validate_livingroom(groups, colliders)
    assert report["status"] == "FAIL"
    assert any(
        c["rule"] == "tv_support" and c["status"] == "FAIL" for c in report["checks"]
    )


def test_concave_outline_rejects_overhang():
    floor = Polygon([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)])
    obj = _box("overhang", (1, 1, 1), (1.2, 0.75, 0.5))
    bpy.context.view_layer.update()
    assert not footprint_inside(floor, obj)


def test_unclassified_scene_has_no_validation():
    assert validate_livingroom({}, None) == {"status": "N/A", "checks": []}


def test_cli_returns_failure_and_writes_validation_report(
    livingroom, tmp_path, monkeypatch
):
    groups, colliders, seat, _ = livingroom
    seat.item().location.x = 10
    monkeypatch.setattr(pf.ops.object, "clear_scene", lambda: None)
    monkeypatch.setattr(generate, "_resolve_all_generators", lambda _: [])
    monkeypatch.setattr(
        generate,
        "execute_generators",
        lambda **_: {
            "objects": groups["floor"] + groups["wall"] + groups["furniture"],
            "colliders": colliders,
            "semantic_objects": groups,
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["infinigen", "fixture", "--validate-layout", "--output", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as exc:
        generate._main()
    assert exc.value.code == 1
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["layout_validation"]["status"] == "FAIL"
    assert any(
        check["rule"] == "inside_floor_outline" and check["status"] == "FAIL"
        for check in metadata["layout_validation"]["checks"]
    )
