# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import json
import sys
from types import SimpleNamespace

import bpy
import procfunc as pf
import pytest

from infinigen2 import generate
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.quality import score_livingroom


@pytest.fixture
def room_groups():
    floor = pf.ops.primitives.mesh_cube(size=1)
    pf.ops.mesh.transform(floor, scale=(6, 6, 0.1))
    seat = pf.ops.primitives.mesh_cube(size=1)
    seat.item().location.z = 0.55
    bpy.context.view_layer.update()
    return {"floor": [floor], "furniture": [seat], "sofa": [seat]}


def test_absent_preferences_do_not_dilute_score(room_groups):
    quality = score_livingroom(
        {"status": "PASS", "checks": []}, room_groups, [], [], None
    )
    assert quality["eligible"]
    assert quality["soft_score"] == 100
    assert sum(rule["status"] == "N/A" for rule in quality["soft_rules"]) == 3
    assert any(
        rule["rule"] == "tv_viewing" and rule["status"] == "N/A"
        for rule in quality["hard_rules"]
    )


def test_hard_failure_is_independent_of_preference_score(room_groups):
    validation = {
        "status": "FAIL",
        "checks": [{"rule": "wall_intersection", "status": "FAIL", "objects": []}],
    }
    result = score_livingroom(validation, room_groups, [], [], 0)
    assert result["status"] == "FAIL"
    assert not result["eligible"]
    assert result["soft_score"] == 100


def test_preferences_are_weighted_and_clutter_uses_requested_profile(room_groups):
    room_groups["tv"] = [pf.ops.primitives.mesh_cube(size=0.1)]
    checks = [
        {"tv": "tv", "viewers": ["sofa"], "status": "PASS", "preference_score": 0.5}
    ]
    report = score_livingroom(
        {"status": "PASS", "checks": []}, room_groups, checks, [], 100
    )
    assert report["eligible"]
    assert report["soft_score"] == 60
    assert (
        next(r for r in report["soft_rules"] if r["rule"] == "requested_clutter")[
            "detail"
        ]["level"]
        == 100
    )


def test_missing_tv_evidence_is_a_hard_failure(room_groups):
    room_groups["tv"] = [pf.ops.primitives.mesh_cube(size=0.1)]
    quality = score_livingroom(
        {"status": "PASS", "checks": []}, room_groups, None, [], None
    )
    assert not quality["eligible"]
    assert any(
        rule["rule"] == "tv_viewing" and rule["status"] == "FAIL"
        for rule in quality["hard_rules"]
    )


def test_ineligible_scene_writes_diagnostics_without_exporting(tmp_path, monkeypatch):
    def scene():
        floor = pf.ops.primitives.mesh_cube(size=1)
        groups = {"floor": [floor], "furniture": []}
        return SimpleNamespace(
            all_objects=[floor],
            semantic_objects=groups,
            colliders=ccol.collision_set([floor]),
        )

    def exporter():
        pytest.fail("Hard failures should stop the exporter")

    monkeypatch.setattr(
        generate,
        "_resolve_all_generators",
        lambda _: [("scene", "Scene", scene), ("output", "Exporter", exporter)],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infinigen",
            "scene",
            "output",
            "--score-layout",
            "--save_blend",
            "--output",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        generate._main()
    assert exc.value.code == 1
    quality = json.loads((tmp_path / "metadata.json").read_text())["layout_quality"]
    assert quality["status"] == "FAIL"
    assert any(
        rule["rule"] == "required_seating" and rule["status"] == "FAIL"
        for rule in quality["hard_rules"]
    )
    assert not (tmp_path / "scene.blend").exists()
