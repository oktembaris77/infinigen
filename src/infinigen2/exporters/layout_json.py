# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

"""Versioned static layout export in Blender world coordinates."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import bpy
import numpy as np
from mathutils import Vector

from infinigen2.exporters.object_data import object_pose


def read_asset_references(path: Path) -> dict[str, str]:
    references = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(references, dict) or any(
        not key or not isinstance(uri, str) or not urlsplit(uri).path.lower().endswith(".glb")
        for key, uri in references.items()
    ):
        raise ValueError("expected an object mapping instance IDs to GLB paths or URLs")
    return references


def _object_record(row: dict, obj: bpy.types.Object, asset_uri: str | None) -> dict:
    location, rotation, scale = object_pose(obj)
    bounds = np.asarray(obj.bound_box)
    return {
        **row,
        "object_type": obj.type,
        "locked": row.get("locked", False),
        "location_meters": list(location),
        "rotation_euler_rad": list(rotation.to_euler("XYZ")),
        "scale": list(scale),
        "local_bbox_min": bounds.min(axis=0).tolist(),
        "local_bbox_max": bounds.max(axis=0).tolist(),
        "asset_uri": asset_uri,
    }


def collect_layout(
    results: dict,
    scene_objects: list[dict],
    seed: int,
    frame: int,
    asset_references: dict[str, str],
) -> dict:
    groups = results.get("semantic_objects", {})
    floors = groups.get("floor", ())
    if len(floors) != 1:
        raise ValueError("--layout-json requires a scene with one semantic floor")
    bpy.context.scene.frame_set(frame)
    visible = [row for row in scene_objects if not row["collider_only"]]
    unknown = asset_references.keys() - {row["instance_id"] for row in visible}
    if unknown:
        raise ValueError(f"Unknown visible layout instance IDs: {sorted(unknown)}")

    objects = []
    openings = []
    configured = {row["object_name"]: row for row in results.get("configured_openings", ())}
    for row in visible:
        obj = bpy.data.objects[row["object_name"]]
        record = _object_record(row, obj, asset_references.get(row["instance_id"]))
        spec = configured.get(obj.name)
        kind = spec["kind"] if spec else obj.get("infinigen_layout_opening", row["category"])
        if kind in {"door", "window"}:
            record["category"] = kind
            if spec is not None:
                record["locked"] = record["locked"] or spec["locked"]
            openings.append({**(spec or {}), "kind": kind, "instance_id": row["instance_id"]})
        objects.append(record)

    floor = floors[0].item()
    bounds = np.array([floor.matrix_world @ Vector(corner) for corner in floor.bound_box])
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    rings = results.get("boundary_rings")
    if rings is None:
        x0, y0 = lo[:2]
        x1, y1 = hi[:2]
        rings = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
    dimensions = results.get("room_dimensions")
    return {
        "schema_version": 1,
        "seed": hex(seed),
        "frame": frame,
        "coordinate_system": {"up": "+Z", "handedness": "right", "units": "meters"},
        "room": {
            "boundary_rings": rings,
            "dimensions_meters": list(dimensions) if dimensions is not None else None,
            "floor_elevation_meters": float(hi[2]),
            "wall_segments": results.get("opening_walls", ()),
            "wall_instance_ids": [row["instance_id"] for row in objects if row["category"] == "wall"],
            "openings": openings,
        },
        "objects": objects,
    }


def write_layout(path: Path, layout: dict) -> None:
    """Replace a completed layout atomically."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(layout, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
