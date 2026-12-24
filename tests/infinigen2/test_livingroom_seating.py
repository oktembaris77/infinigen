# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import json
import sys

import bpy
import numpy as np
import procfunc as pf
import pytest

from infinigen2 import generate
from infinigen2.objects.sofa import SofaResult
from infinigen2.scenes.placement.retry import PlacementExhausted
from infinigen2.scenes.room.livingroom_seating import retry_seating_group
from infinigen2.scenes.room.sofa_setup import SofaSetupResult, TVSetupResult


def _mesh(name):
    obj = pf.ops.primitives.mesh_cube(size=1)
    obj.item().name = name
    return obj


def _seat(name, valid):
    mesh = _mesh(name)
    sofa = SofaResult(mesh, pf.Vector((0, 0, 0)), pf.Vector((0, 1, 0)), 0)
    return SofaSetupResult([mesh], [sofa] if valid else [], [], [], [], [], [])


def test_retry_cleans_rejected_group_and_preserves_existing_geometry():
    locked = _mesh("locked_geometry")
    locked.item().location.x = 2.0
    names = iter(["first", "second"])

    def sofas(_):
        return _seat(next(names), True)

    def tvs(_, group):
        if group.all_objects[0].item().name == "first":
            _mesh("rejected_tv")
            return []
        stand, tv = _mesh("stand"), _mesh("tv")
        return [TVSetupResult(stand, tv, [stand, tv], 1.2)]

    result = retry_seating_group(np.random.default_rng(0), sofas, tvs)
    assert result.attempts == 2
    assert [o.item().name for o in result.sofas.all_objects] == ["second"]
    assert result.tv_setups[0].tv.item().name == "tv"
    assert bpy.data.objects.get("first") is None
    assert bpy.data.objects.get("rejected_tv") is None
    assert bpy.data.objects.get("locked_geometry") == locked.item()
    assert locked.item().location.x == 2.0


def test_retry_accepts_seating_only_after_tv_budget():
    attempts = iter(["first", "second", "third"])

    def tvs(_, __):
        _mesh("discarded_tv")
        return []

    result = retry_seating_group(
        np.random.default_rng(0), lambda _: _seat(next(attempts), True), tvs
    )
    assert result.attempts == 3
    assert result.tv_setups == []
    assert [o.item().name for o in result.sofas.all_objects] == ["first"]
    assert all(
        bpy.data.objects.get(name) is None
        for name in ("second", "third", "discarded_tv")
    )


def test_retry_fails_if_no_sofas_can_be_placed():
    initial = set(bpy.data.objects)

    def tvs(_, __):
        pytest.fail("A TV candidate needs a valid seating group")

    with pytest.raises(PlacementExhausted) as exc:
        retry_seating_group(
            np.random.default_rng(0), lambda _: _seat("failed", False), tvs
        )
    assert exc.value.group == "livingroom_seating"
    assert exc.value.attempts == 3
    assert set(bpy.data.objects) == initial


def test_cli_reports_required_group_failure(tmp_path, monkeypatch):
    def exhausted(**_):
        raise PlacementExhausted("livingroom_seating", 3)

    monkeypatch.setattr(generate, "_resolve_all_generators", lambda _: [])
    monkeypatch.setattr(generate, "execute_generators", exhausted)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infinigen",
            "fixture",
            "--retry-livingroom",
            "--seed",
            "0",
            "--output",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        generate._main()
    assert exc.value.code == 1
    report = json.loads((tmp_path / "layout_generation_failure.json").read_text())
    assert report == {
        "seed": "0x0",
        "status": "FAIL",
        "group": "livingroom_seating",
        "attempts": 3,
    }
    assert not (tmp_path / "metadata.json").exists()


def test_invalid_tv_group_can_fall_back_without_leaking_objects():
    def tvs(_, __):
        stand, tv = _mesh("blocked_stand"), _mesh("blocked_tv")
        return [TVSetupResult(stand, tv, [stand, tv], 1.2)]

    result = retry_seating_group(
        np.random.default_rng(0),
        lambda _: _seat("seat", True),
        tvs,
        accept_group=lambda _, tvs: not tvs,
    )
    assert result.tv_setups == []
    assert result.attempts == 3
    assert len(result.sofas.sofas) == 1
    assert not any(
        obj.name.startswith(("blocked_stand", "blocked_tv")) for obj in bpy.data.objects
    )
