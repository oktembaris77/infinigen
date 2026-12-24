# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import procfunc as pf
import shapely

from infinigen2.scenes.house.floor_plan import PolygonRings, house_room_polygon
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.polygon_clearance import (
    audit_polygon_passage,
    entrance_reachable,
    passage_regions,
    world_footprint,
)
from infinigen2.scenes.placement.polygon_clearance import (
    footprint_inside as footprint_inside,
)
from infinigen2.scenes.room.seating_relationships import (
    coffee_table_centered_on_rug,
    coffee_table_reachable,
    rug_in_front,
    side_table_reachable,
)
from infinigen2.scenes.setup_utils import bbox_face_grounded

SUPPORT_TOLERANCE = 0.03


@dataclass(frozen=True)
class LayoutCheck:
    rule: str
    status: Literal["PASS", "FAIL", "N/A"]
    objects: list[str]


def center_supported(
    obj: pf.MeshObject, beneath: ccol.CollisionSet, max_gap: float = SUPPORT_TOLERANCE
) -> bool:
    """Probe below the center of the bottom of an object with a narrow base."""
    lo, hi = pf.ops.attr.bbox_min_max(obj, global_coords=True)
    origin = np.array([[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]])
    hits, _, _ = ccol.raycast(beneath, origin, np.array([[0.0, 0.0, -1.0]]))
    return bool(len(hits) and origin[0, 2] - hits[0, 2] <= max_gap)


def _seating_relationship_checks(
    groups: dict[str, list[pf.MeshObject]],
) -> list[LayoutCheck]:
    checks: list[LayoutCheck] = []
    sofas = groups.get("sofa", [])
    for rule, category, related in (
        ("side_table_reach", "side_table", side_table_reachable),
        ("coffee_table_reach", "coffee_table", coffee_table_reachable),
        ("rug_in_front", "rug", rug_in_front),
    ):
        for obj in groups.get(category, []):
            if sofas:
                matches = [sofa for sofa in sofas if related(sofa, obj)]
                checks.append(
                    LayoutCheck(
                        rule,
                        "PASS" if matches else "FAIL",
                        [obj.item().name, *(sofa.item().name for sofa in matches)],
                    )
                )
    for rug in groups.get("centered_rug", []):
        for table in groups.get("coffee_table", []):
            centered = coffee_table_centered_on_rug(table, rug)
            checks.append(
                LayoutCheck(
                    "coffee_table_rug_center",
                    "PASS" if centered else "FAIL",
                    [table.item().name, rug.item().name],
                )
            )
    return checks


def _decoration_support_checks(
    groups: dict[str, list[pf.MeshObject]], colliders: ccol.CollisionSet | None
) -> list[LayoutCheck]:
    excluded = {obj.item() for key in ("sofa", "rug") for obj in groups.get(key, [])}
    supports = {
        obj.item().name: obj
        for obj in (() if colliders is None else colliders.objs)
        if obj.item() not in excluded
    }
    support_sets = {}
    checks = []
    for category in ("floor_decoration", "surface_decoration", "small_clutter"):
        for obj in groups.get(category, []):
            name = obj.item().get("infinigen_support_name")
            support = supports.get(name)
            grounded = False
            if support is not None and support.item() != obj.item():
                if name not in support_sets:
                    support_sets[name] = ccol.collision_set([support], cache=colliders)
                grounded = bbox_face_grounded(
                    obj, support_sets[name], "bottom", SUPPORT_TOLERANCE
                )
            objects = [obj.item().name] if name is None else [obj.item().name, name]
            checks.append(
                LayoutCheck(
                    "decoration_support", "PASS" if grounded else "FAIL", objects
                )
            )
    return checks


def _entrance_checks(
    region, footprints, openings: tuple[dict, ...]
) -> list[LayoutCheck]:
    doors = [opening for opening in openings if opening["kind"] == "door"]
    if not doors:
        return []
    regions = passage_regions(region, footprints)
    return [
        LayoutCheck(
            "door_access_from_room",
            "PASS"
            if entrance_reachable(regions, door["position_xy"], door["inward_xy"])
            else "FAIL",
            [door["object_name"]],
        )
        for door in doors
    ]


def validate_livingroom(
    groups: dict[str, list[pf.MeshObject]],
    colliders: ccol.CollisionSet | None,
    boundary_rings: PolygonRings | None = None,
    configured_openings: tuple[dict, ...] = (),
) -> dict:
    """Inspect the final living-room arrangement using its declared object groups."""
    if "furniture" not in groups or not groups.get("floor"):
        return {"status": "N/A", "checks": []}

    checks: list[LayoutCheck] = []

    def record(rule: str, passed: bool, *objects: pf.MeshObject) -> None:
        checks.append(
            LayoutCheck(
                rule, "PASS" if passed else "FAIL", [o.item().name for o in objects]
            )
        )

    floor = groups["floor"][0]
    floor_min, floor_max = pf.ops.attr.bbox_min_max(floor, global_coords=True)
    region = (
        shapely.box(*floor_min[:2], *floor_max[:2])
        if boundary_rings is None
        else house_room_polygon(boundary_rings)
    )
    floor_colliders = ccol.collision_set([floor], cache=colliders)
    supported = {
        obj.item(): obj
        for category in ("tv", "throw_pillow", "monitor")
        for obj in groups.get(category, [])
    }
    rugs = {obj.item() for obj in groups.get("rug", [])}
    bulky = [
        obj
        for obj in groups["furniture"]
        if obj.item() not in supported and obj.item() not in rugs
    ]
    for obj in groups["furniture"]:
        record("inside_floor_outline", footprint_inside(region, obj), obj)
    for obj in bulky:
        record(
            "floor_support",
            bbox_face_grounded(obj, floor_colliders, "bottom", SUPPORT_TOLERANCE),
            obj,
            floor,
        )

    walls = ccol.collision_set(groups.get("wall", []), cache=colliders)
    for obj in bulky:
        if walls.objs:
            record("wall_intersection", not ccol.intersection_test(walls, obj), obj)
    bulky_colliders = ccol.collision_set(bulky, cache=colliders)
    if len(bulky_colliders.objs) > 1:
        record(
            "furniture_intersection",
            not ccol.any_self_collision(bulky_colliders),
            *bulky,
        )

    for tv in groups.get("tv", []):
        stand = next(
            (s for s in groups.get("tv_stand", []) if s.item() == tv.item().parent),
            None,
        )
        record(
            "tv_support",
            stand is not None
            and center_supported(tv, ccol.collision_set([stand], cache=colliders)),
            *((tv,) if stand is None else (tv, stand)),
        )

    for doorway in groups.get("door_clearance", []):
        record(
            "door_clearance",
            not ccol.intersection_test(bulky_colliders, doorway),
            doorway,
        )
    checks.extend(_seating_relationship_checks(groups))
    checks.extend(_decoration_support_checks(groups, colliders))
    passage = None
    if boundary_rings is not None:
        floor_objects = bulky + groups.get("floor_decoration", [])
        footprints = [world_footprint(obj) for obj in floor_objects]
        passage = audit_polygon_passage(region, footprints)
        record("polygon_passage", passage["status"] == "PASS", *floor_objects)
        checks.extend(_entrance_checks(region, footprints, configured_openings))
    for rule in (
        "inside_floor_outline",
        "floor_support",
        "wall_intersection",
        "furniture_intersection",
        "tv_support",
        "door_clearance",
        "side_table_reach",
        "coffee_table_reach",
        "rug_in_front",
        "coffee_table_rug_center",
        "decoration_support",
    ):
        if not any(check.rule == rule for check in checks):
            checks.append(LayoutCheck(rule, "N/A", []))
    return {
        "status": "FAIL" if any(check.status == "FAIL" for check in checks) else "PASS",
        "checks": [asdict(check) for check in checks],
        **({"passage": passage} if passage is not None else {}),
    }
