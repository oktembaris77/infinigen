# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from dataclasses import asdict

import procfunc as pf
import shapely

from infinigen2.scenes.house.floor_plan import PolygonRings, house_room_polygon
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.polygon_clearance import (
    footprint_inside,
    world_footprint,
)
from infinigen2.scenes.placement.validation import LayoutCheck, _entrance_checks
from infinigen2.scenes.room.bedroom_access import (
    bed_head_at_wall,
    nightstand_at_head,
    wardrobe_front_clear,
)
from infinigen2.scenes.setup_utils import bbox_face_grounded


def validate_bedroom(
    groups: dict[str, list[pf.MeshObject]],
    colliders: ccol.CollisionSet | None,
    boundary_rings: PolygonRings | None,
    configured_openings: tuple[dict, ...],
) -> dict:
    checks: list[LayoutCheck] = []

    def record(rule: str, valid: bool, *objects: pf.MeshObject) -> None:
        checks.append(
            LayoutCheck(
                rule, "PASS" if valid else "FAIL", [obj.item().name for obj in objects]
            )
        )

    beds = groups.get("bed", [])
    stands = groups.get("nightstand", [])
    wardrobes = groups.get("bedroom_storage", [])
    table_items = beds + stands + wardrobes
    record("required_bed", bool(beds), *beds)
    if groups.get("floor"):
        floor = groups["floor"][0]
        lo, hi = pf.ops.attr.bbox_min_max(floor, global_coords=True)
        region = (
            shapely.box(*lo[:2], *hi[:2])
            if boundary_rings is None
            else house_room_polygon(boundary_rings)
        )
        floor_colliders = ccol.collision_set([floor], cache=colliders)
        for obj in table_items:
            record("inside_floor_outline", footprint_inside(region, obj), obj)
            record(
                "floor_support",
                bbox_face_grounded(obj, floor_colliders, "bottom", 0.03),
                obj,
            )
        checks.extend(
            _entrance_checks(
                region, list(map(world_footprint, table_items)), configured_openings
            )
        )

    walls = ccol.collision_set(groups.get("wall", []), cache=colliders)
    for bed in beds:
        record("bed_head_at_wall", bed_head_at_wall(bed, walls), bed)
    for stand in stands:
        related = [bed for bed in beds if nightstand_at_head(bed, stand)]
        record("nightstand_at_head", bool(related), stand, *related)

    excluded = {
        obj.item()
        for category in ("door_clearance", "wardrobe_clearance")
        for obj in groups.get(category, [])
    }
    objects = () if colliders is None else colliders.objs
    for wardrobe in wardrobes:
        obstacles = ccol.collision_set(
            [
                obj
                for obj in objects
                if obj.item() != wardrobe.item() and obj.item() not in excluded
            ],
            cache=colliders,
        )
        record("wardrobe_access", wardrobe_front_clear(wardrobe, obstacles), wardrobe)

    for rule in ("nightstand_at_head", "wardrobe_access"):
        if not any(check.rule == rule for check in checks):
            checks.append(LayoutCheck(rule, "N/A", []))
    return {
        "room_type": "bedroom",
        "status": "FAIL" if any(check.status == "FAIL" for check in checks) else "PASS",
        "checks": [asdict(check) for check in checks],
    }
