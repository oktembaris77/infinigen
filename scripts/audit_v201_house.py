"""Reproduce the furnished-house physical audit on a chosen seed."""

import argparse
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import procfunc as pf
import shapely

from infinigen2 import generate
from infinigen2.scenes.house import furnishings
from infinigen2.scenes.house.floor_plan import house_room_polygon
from infinigen2.scenes.placement import collision
from infinigen2.scenes.placement.polygon_clearance import (
    entrance_reachable,
    footprint_inside,
    passage_regions,
    world_footprint,
)
from infinigen2.scenes.placement.validation import SUPPORT_TOLERANCE, center_supported
from infinigen2.scenes.room import kitchen_setup
from infinigen2.scenes.setup_utils import back_face_grounded, bbox_face_grounded


def doorway_approach(region, center):
    point = shapely.Point(center)
    edges = itertools.pairwise(shapely.orient_polygons(region).exterior.coords)
    start, end = min(edges, key=lambda edge: shapely.LineString(edge).distance(point))
    # Shared doors store a wall centerline point. Clearance starts at the
    # actual room-side edge of that wall.
    edge = shapely.LineString([start, end])
    position = edge.interpolate(edge.project(point))
    x, y = np.subtract(end, start)
    return (position.x, position.y), np.array([-y, x]) / np.hypot(x, y)


def audit_room(room, objects, decorations, hardware_targets):
    region = house_room_polygon(room.boundary_rings)
    meshes = [obj for obj in objects if obj.item().type == "MESH"]
    sets = {obj.item().name: collision.collision_set([obj]) for obj in meshes}
    floor = collision.collision_set([room.floor])
    floor_objects = []
    elevated = {}
    for obj in meshes:
        name = obj.item().name
        if bbox_face_grounded(obj, floor, "bottom", SUPPORT_TOLERANCE):
            floor_objects.append(obj)
            continue
        elevated[name] = [
            support for support, surface in sets.items()
            if support != name and center_supported(obj, surface)
        ]
    mounted = {}
    for obj in meshes:
        targets = hardware_targets.get(obj.item())
        if targets is not None:
            mounted[obj.item().name] = back_face_grounded(
                obj, collision.collision_set(targets), margin=0.003
            )

    # Build the support set from the final room and exclude the tested object.
    # Report the five-point floor-style probe and center probe independently.
    decoration_support = {}
    supports = [obj for obj in room.all_objects if obj.item().type == "MESH"]
    cache = collision.collision_set(supports)
    by_name = {obj.item().name: obj for obj in supports}
    bounds = {
        obj.item(): pf.ops.attr.bbox_min_max(obj, global_coords=True)
        for obj in supports
    }
    for obj in decorations:
        name = obj.item().name
        declared = obj.item().get("infinigen_support_name")
        if declared:
            candidates = [by_name[declared]] if declared in by_name else []
        else:
            lo, hi = bounds[obj.item()]
            # Vertical support rays cannot hit a mesh whose horizontal bounds
            # are disjoint from the supported object's complete bounds.
            candidates = [
                support for support in supports
                if support.item() != obj.item()
                and np.all(bounds[support.item()][0][:2] <= hi[:2] + 1e-6)
                and np.all(bounds[support.item()][1][:2] >= lo[:2] - 1e-6)
            ]
        beneath = collision.collision_set(candidates, cache=cache)
        decoration_support[name] = {
            "declared_support": declared,
            "bottom_face": bbox_face_grounded(obj, beneath, "bottom", SUPPORT_TOLERANCE),
            "center": center_supported(obj, beneath),
        }
    # Include elevated footprints in this conservative approach diagnostic.
    passage = passage_regions(region, [world_footprint(obj) for obj in meshes])
    return {
        "room": room.room_index,
        "mesh_count": len(meshes),
        "valid_boundary": region.is_valid and region.area > 0,
        "outside": [obj.item().name for obj in meshes if not footprint_inside(region, obj)],
        "floor_supported": [obj.item().name for obj in floor_objects],
        "elevated_support_candidates": elevated,
        "mounted_hardware": mounted,
        "decoration_support": decoration_support,
        "raw_mesh_intersections": [
            [a.item().name, b.item().name] for a, b in itertools.combinations(meshes, 2)
            if collision.intersection_test(sets[a.item().name], b)
        ],
        "doors": {
            wall: entrance_reachable(passage, *doorway_approach(region, center))
            for wall, center in room.doorway_centers.items()
        },
    }


def audit_house(seed, room_count):
    captured = []
    decorations = []
    hardware_targets = {}
    setup = furnishings.setup_from_space_rand
    furnish = furnishings.furnish_house_room_rand
    hardware = kitchen_setup._hardware_rand

    def capture(*args, **kwargs):
        result = setup(*args, **kwargs)
        captured.append(result.all_objects)
        return result

    def capture_decoration(*args, **kwargs):
        result = furnish(*args, **kwargs)
        primary = {obj.item() for obj in captured[-1]}
        decorations.append([
            obj for obj in result.all_objects
            if obj.item().type == "MESH" and obj.item() not in primary
        ])
        return result

    def capture_hardware(rng, parents, height, colliders):
        result = hardware(rng, parents, height, colliders)
        hardware_targets.update((obj.item(), tuple(parents)) for obj in result)
        return result

    with (
        patch.object(furnishings, "setup_from_space_rand", capture),
        patch.object(furnishings, "furnish_house_room_rand", capture_decoration),
        patch.object(kitchen_setup, "_hardware_rand", capture_hardware),
    ):
        house = furnishings.house_furnished_rand(
            np.random.default_rng(seed), dimensions=(10, 8),
            room_count=room_count, height=3,
        )
    rooms = [
        audit_room(room, objects, decor, hardware_targets)
        for room, objects, decor in zip(house.rooms, captured, decorations, strict=True)
    ]
    regions = [house_room_polygon(room.boundary_rings) for room in house.rooms]
    return {
        "seed": seed,
        "expected_rooms": room_count,
        "actual_rooms": len(rooms),
        "room_overlap_m2": sum(a.intersection(b).area for a, b in itertools.combinations(regions, 2)),
        "rooms": rooms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rooms", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with generate.skip_teardown_on_exit():
        result = audit_house(args.seed, args.rooms)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
