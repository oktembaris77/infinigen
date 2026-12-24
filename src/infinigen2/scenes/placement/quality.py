# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import numpy as np
import procfunc as pf
import shapely

from infinigen2.scenes.house.floor_plan import PolygonRings, house_room_polygon
from infinigen2.scenes.room.seating_relationships import coffee_table_reachable

CLUTTER_REFERENCE_DENSITY = 3.0
DECORATION_CATEGORIES = ("floor_decoration", "surface_decoration", "small_clutter")


def _outline(obj: pf.MeshObject):
    corners = pf.ops.attr.bbox_corners(obj, global_coords=True)
    return shapely.MultiPoint(corners[:, :2]).convex_hull


def _preference(rule: str, weight: float, value: float | None, detail: dict) -> dict:
    return {
        "rule": rule,
        "status": "N/A" if value is None else "SCORED",
        "score": None if value is None else round(float(np.clip(value, 0, 1)) * 100, 2),
        "weight": weight,
        "detail": detail,
    }


def _floor_preference(groups: dict[str, list[pf.MeshObject]], region) -> dict:
    elevated = {
        obj.item()
        for category in ("tv", "monitor", "throw_pillow", "rug")
        for obj in groups.get(category, [])
    }
    obstacles = [
        _outline(obj)
        for category in ("furniture", "floor_decoration")
        for obj in groups.get(category, [])
        if obj.item() not in elevated
    ]
    occupied = shapely.union_all(obstacles).intersection(region).area
    free_fraction = 1 - occupied / region.area
    return _preference(
        "free_floor_area",
        2,
        (free_fraction - 0.35) / 0.30,
        {"free_fraction": round(free_fraction, 4), "full_score_at": 0.65},
    )


def _coffee_table_preference(groups: dict[str, list[pf.MeshObject]]) -> dict:
    gaps = []
    for table in groups.get("coffee_table", []):
        candidates = [
            _outline(table).distance(_outline(sofa))
            for sofa in groups.get("sofa", [])
            if coffee_table_reachable(sofa, table)
        ]
        if candidates:
            gaps.append(min(candidates, key=lambda gap: abs(gap - 0.45)))
    value = (
        None
        if not gaps
        else float(np.mean([1 - abs(gap - 0.45) / 0.45 for gap in gaps]))
    )
    return _preference(
        "coffee_table_reach_margin",
        1,
        value,
        {"gaps_m": [round(gap, 3) for gap in gaps], "preferred_gap_m": 0.45},
    )


def _clutter_preference(
    scene_objects: list[dict], level: int | None, area: float
) -> dict:
    counts = {
        category: sum(
            obj["category"] == category and "support_instance_id" in obj
            for obj in scene_objects
        )
        for category in DECORATION_CATEGORIES
    }
    observed = sum(counts.values()) / area
    target = None if level is None else CLUTTER_REFERENCE_DENSITY * level / 100
    value = None if target is None else 1 - abs(observed - target) / max(1.0, target)
    return _preference(
        "requested_clutter",
        1,
        value,
        {
            "level": level,
            "placed_by_category": counts,
            "actual_per_m2": round(observed, 3),
            "target_per_m2": target,
        },
    )


def score_livingroom(
    validation: dict,
    groups: dict[str, list[pf.MeshObject]],
    tv_checks: list[dict] | None,
    scene_objects: list[dict],
    clutter_level: int | None,
    boundary_rings: PolygonRings | None = None,
) -> dict:
    """Report preference scores separately from eligibility under required rules."""
    if validation["status"] == "N/A":
        return {
            "status": "N/A",
            "eligible": None,
            "soft_score": None,
            "hard_rules": [],
            "soft_rules": [],
        }

    hard = []
    for check in validation["checks"]:
        status = check["status"]
        hard.append(
            {
                **check,
                "reason": {
                    "PASS": "The geometry satisfied the check.",
                    "FAIL": "The geometry violated the check.",
                    "N/A": "The required scene relationship is absent.",
                }[status],
            }
        )
    sofas = groups.get("sofa", [])
    hard.append(
        {
            "rule": "required_seating",
            "status": "PASS" if sofas else "FAIL",
            "objects": [obj.item().name for obj in sofas],
            "reason": "The room has seating."
            if sofas
            else "The living room has no sofa.",
        }
    )
    if tv_checks:
        for check in tv_checks:
            hard.append(
                {
                    "rule": "tv_viewing",
                    "status": check["status"],
                    "objects": [check["tv"], *check["viewers"]],
                    "reason": "At least one sofa has a usable view."
                    if check["viewers"]
                    else "No sofa meets the direction, distance and sight-line requirements.",
                }
            )
    else:
        no_tv = not groups.get("tv")
        hard.append(
            {
                "rule": "tv_viewing",
                "status": "N/A" if no_tv else "FAIL",
                "objects": [obj.item().name for obj in groups.get("tv", [])],
                "reason": "The room has no TV."
                if no_tv
                else "TV viewing evidence is missing.",
            }
        )

    region = (
        _outline(groups["floor"][0])
        if boundary_rings is None
        else house_room_polygon(boundary_rings)
    )
    tv_values = [
        check["preference_score"]
        for check in tv_checks or []
        if "preference_score" in check
    ]
    soft = [
        _floor_preference(groups, region),
        _coffee_table_preference(groups),
        _preference(
            "tv_viewing_alignment",
            2,
            float(np.mean(tv_values)) if tv_values else None,
            {},
        ),
        _clutter_preference(scene_objects, clutter_level, region.area),
    ]
    applicable = [rule for rule in soft if rule["score"] is not None]
    total = sum(rule["score"] * rule["weight"] for rule in applicable)
    weight = sum(rule["weight"] for rule in applicable)
    eligible = all(rule["status"] != "FAIL" for rule in hard)
    return {
        "status": "PASS" if eligible else "FAIL",
        "eligible": eligible,
        "soft_score": round(total / weight, 2) if weight else None,
        "hard_rules": hard,
        "soft_rules": soft,
    }
