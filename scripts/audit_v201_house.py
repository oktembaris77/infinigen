"""Reproduce the furnished-house physical audit on a chosen seed."""

import argparse
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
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
from infinigen2.scenes.setup_utils import bbox_face_grounded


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


def audit_room(room, objects):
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
    # Include elevated footprints in this conservative approach diagnostic.
    passage = passage_regions(region, [world_footprint(obj) for obj in meshes])
    return {
        "room": room.room_index,
        "mesh_count": len(meshes),
        "valid_boundary": region.is_valid and region.area > 0,
        "outside": [obj.item().name for obj in meshes if not footprint_inside(region, obj)],
        "floor_supported": [obj.item().name for obj in floor_objects],
        "elevated_support_candidates": elevated,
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
    setup = furnishings.setup_from_space_rand

    def capture(*args, **kwargs):
        result = setup(*args, **kwargs)
        captured.append(result.all_objects)
        return result

    with patch.object(furnishings, "setup_from_space_rand", capture):
        house = furnishings.house_furnished_rand(
            np.random.default_rng(seed), dimensions=(10, 8),
            room_count=room_count, height=3,
        )
    rooms = [audit_room(room, objects) for room, objects in zip(house.rooms, captured, strict=True)]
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
