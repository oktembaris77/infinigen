# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import json
from collections import Counter
from pathlib import Path

import bpy
import procfunc as pf
import shapely

from infinigen2.scenes.house.floor_plan import house_room_polygon
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.polygon_clearance import footprint_inside
from infinigen2.util.scene_cleanup import delete_object


class ObjectControlError(ValueError):
    """Requested identities or quantities conflict with the generated scene."""


def read_object_controls(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) - {"source", "lock", "counts"}:
        raise ObjectControlError("Expected source, lock and counts in the control file")
    locks = data.get("lock", [])
    if not isinstance(locks, list) or not all(isinstance(key, str) for key in locks):
        raise ObjectControlError("Lock must be a list of instance IDs")
    if len(set(locks)) != len(locks):
        raise ObjectControlError("Duplicate instance lock")
    counts = data.get("counts", {})
    if not isinstance(counts, dict) or any(
        type(n) is not int or n < 0 for n in counts.values()
    ):
        raise ObjectControlError("Counts must map categories to nonnegative integers")
    source = data.get("source")
    if locks and not isinstance(source, str):
        raise ObjectControlError("A source .blend is required for locks")
    return {
        "locks": locks,
        "counts": counts,
        "source": path.parent / source if locks else None,
    }


def _source_objects(source, locks):
    try:
        metadata = json.loads((source.parent / "metadata.json").read_text())
        rows = {row["instance_id"]: row for row in metadata["scene_objects"]}
        return [rows[key] for key in locks]
    except (OSError, ValueError, KeyError) as exc:
        raise ObjectControlError(f"Could not resolve locked instances: {exc}") from exc


def _check_candidate(source, target, data):
    if source.type != "MESH" or source.parent or source.children:
        raise ObjectControlError("Only independent mesh objects can be locked")
    if target.parent or target.children:
        raise ObjectControlError("The replacement has a dependent object hierarchy")
    if source.get("infinigen_support_instance_id"):
        raise ObjectControlError("Supported objects require a locked dependency")
    groups = data.get("semantic_objects", {})
    floors = groups.get("floor", [])
    if floors:
        lo, hi = pf.ops.attr.bbox_min_max(floors[0], global_coords=True)
        rings = data.get("boundary_rings")
        region = house_room_polygon(rings) if rings else shapely.box(*lo[:2], *hi[:2])
        if not footprint_inside(region, pf.MeshObject(source)):
            raise ObjectControlError("Locked footprint is outside the requested room")
    colliders = data.get("colliders")
    if colliders:
        obstacles = ccol.collision_set(
            [obj for obj in colliders.objs if obj.item() != target], cache=colliders
        )
        if ccol.intersection_test(obstacles, pf.MeshObject(source)):
            raise ObjectControlError("Locked placement intersects current geometry")


def apply_object_controls(data: dict, records: list[dict], controls: dict) -> None:
    counts = Counter(row["category"] for row in records if not row["collider_only"])
    conflicts = {
        key: {"requested": count, "actual": counts[key]}
        for key, count in controls["counts"].items()
        if counts[key] != count
    }
    if conflicts:
        raise ObjectControlError(f"Exact object counts unavailable: {conflicts}")
    if not controls["locks"]:
        return

    source = controls["source"]
    old_rows = _source_objects(source, controls["locks"])
    current = {row["instance_id"]: row for row in records}
    targets = []
    used = set()
    for old in old_rows:
        row = current.get(old["instance_id"])
        if (
            row is None
            or row["category"] != old["category"]
            or row["object_name"] in used
        ):
            row = next(
                (
                    r
                    for r in records
                    if r["category"] == old["category"] and r["object_name"] not in used
                ),
                None,
            )
        if row is None or row["collider_only"] or old["collider_only"]:
            raise ObjectControlError(f"No replaceable object for {old['instance_id']}")
        used.add(row["object_name"])
        targets.append(bpy.data.objects[row["object_name"]])

    try:
        with bpy.data.libraries.load(str(source), link=False) as (available, loaded):
            names = [row["object_name"] for row in old_rows]
            if any(name not in available.objects for name in names):
                raise ObjectControlError(
                    "A locked object is absent from the source .blend"
                )
            loaded.objects = names
    except OSError as exc:
        raise ObjectControlError(str(exc)) from exc

    for old, target, obj in zip(old_rows, targets, loaded.objects, strict=True):
        if obj is None or obj.get("infinigen_instance_id") != old["instance_id"]:
            raise ObjectControlError(
                "The source Blender identity differs from its metadata"
            )
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        _check_candidate(obj, target, data)
        replacement = pf.MeshObject(obj)
        for key in ("objects", "all_objects"):
            if key in data:
                data[key] = [
                    replacement if item.item() == target else item for item in data[key]
                ]
        for key, group in data.get("semantic_objects", {}).items():
            data["semantic_objects"][key] = [
                replacement if item.item() == target else item for item in group
            ]
        colliders = data.get("colliders")
        if colliders:
            data["colliders"] = ccol.collision_set(
                [
                    replacement if item.item() == target else item
                    for item in colliders.objs
                ],
                cache=colliders,
            )
        name = target.name
        delete_object(target)
        obj.name = name
        obj["infinigen_locked_id"] = old["instance_id"]
        obj.lock_location = obj.lock_rotation = obj.lock_scale = (True, True, True)
