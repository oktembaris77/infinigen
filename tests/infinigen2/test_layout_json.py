# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import json
from types import SimpleNamespace

import bpy
import numpy as np
import pytest

from infinigen2.exporters.layout_json import collect_layout, read_asset_references, write_layout
from infinigen2.exporters.object_data import collect_object_data
from infinigen2.exporters.util.blender_render import configure_object_index_table


def test_layout_pose_matches_npz_and_keeps_opening_and_asset_reference(tmp_path):
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    try:
        obj.location = (1.25, -0.5, 0.8)
        obj.rotation_euler = (0.1, -0.4, 1.2)
        obj.scale = (1.2, 0.9, 0.7)
        configure_object_index_table()
        frame = bpy.context.scene.frame_current
        reference_path = tmp_path / "references.json"
        reference_path.write_text('{"opening": "models/window.glb"}')
        references = read_asset_references(reference_path)
        rows = [{"instance_id": "opening", "object_name": obj.name,
                 "category": "window", "collider_only": False}]
        results = {
            "semantic_objects": {"floor": [SimpleNamespace(item=lambda: obj)]},
            "configured_openings": [
                {"object_name": obj.name, "kind": "window", "locked": True, "wall": 2}
            ],
        }
        layout = collect_layout(results, rows, 5, frame, references)
        write_layout(tmp_path / "layout.json", layout)
        result = json.loads((tmp_path / "layout.json").read_text())
        (record,) = result["objects"]
        npz = collect_object_data([obj], frame, frame)
        for field in ("location_meters", "rotation_euler_rad", "scale",
                      "local_bbox_min", "local_bbox_max"):
            np.testing.assert_allclose(record[field], npz[field][0, :, 0], atol=1e-6)
        assert record["locked"]
        assert record["asset_uri"] == "models/window.glb"
        assert result["room"]["openings"][0]["instance_id"] == record["instance_id"]
        with pytest.raises(ValueError, match="Unknown visible layout instance IDs"):
            collect_layout(results, rows, 5, frame, {"unknown": "models/model.glb"})
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
