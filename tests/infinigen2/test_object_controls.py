# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import json

import pytest

from infinigen2.scenes.placement.object_controls import (
    ObjectControlError,
    apply_object_controls,
    read_object_controls,
)


def test_exact_counts_fail_on_conflict():
    records = [{"category": "sofa", "collider_only": False}]
    apply_object_controls({}, records, {"counts": {"sofa": 1}, "locks": []})
    with pytest.raises(ObjectControlError, match="Exact object counts"):
        apply_object_controls({}, records, {"counts": {"sofa": 2}, "locks": []})


def test_lock_requires_source_and_unique_ids(tmp_path):
    config = tmp_path / "controls.json"
    config.write_text(json.dumps({"lock": ["obj-000001"]}))
    with pytest.raises(ObjectControlError, match="source"):
        read_object_controls(config)
    config.write_text(json.dumps({"source": "old.blend", "lock": ["x", "x"]}))
    with pytest.raises(ObjectControlError, match="Duplicate"):
        read_object_controls(config)
    config.write_text(json.dumps({"source": "old.blend", "lock": ["x"]}))
    assert read_object_controls(config)["source"] == tmp_path / "old.blend"
