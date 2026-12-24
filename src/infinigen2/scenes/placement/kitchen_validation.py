# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from dataclasses import asdict

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.polygon_clearance import world_footprint
from infinigen2.scenes.placement.validation import LayoutCheck
from infinigen2.scenes.room.kitchen_appliances import (
    appliance_front_clear,
    counter_work_area_clear,
    supported_cooktop,
)


def validate_kitchen(groups, colliders, *, equipped=False):
    checks = []

    def add(rule, ok, objects=()):
        checks.append(
            LayoutCheck(
                rule, "PASS" if ok else "FAIL", [obj.item().name for obj in objects]
            )
        )

    counters = groups.get("countertop", [])
    sinks = groups.get("sink", [])
    cooktops = groups.get("cooktop", [])
    refrigerators = groups.get("refrigerator", [])
    add("required_countertop", bool(counters), counters)
    add("required_sink", bool(sinks), sinks)
    if equipped:
        add("required_cooktop", bool(cooktops), cooktops)
        add("required_refrigerator", bool(refrigerators), refrigerators)
    for sink in sinks:
        footprint = world_footprint(sink)
        supporting = [
            counter
            for counter in counters
            if world_footprint(counter).buffer(0.01).covers(footprint)
        ]
        add("sink_within_counter", bool(supporting), [sink, *supporting])
        add(
            "sink_access",
            any(counter_work_area_clear(sink, counter, colliders) for counter in supporting),
            [sink, *supporting],
        )
    for hob in cooktops:
        placed_on = hob.item().get("infinigen_support_name")
        support = [counter for counter in counters if counter.item().name == placed_on]
        add(
            "cooktop_support",
            bool(support) and supported_cooktop(hob, support[0], colliders),
            [hob, *support],
        )
        if support:
            add("cooktop_access", counter_work_area_clear(hob, support[0], colliders), [hob])
    helpers = {
        obj.item()
        for category in ("door_clearance", "kitchen_clearance")
        for obj in groups.get(category, [])
    }
    for refrigerator in refrigerators:
        obstacles = ccol.collision_set(
            [
                obj
                for obj in colliders.objs
                if obj.item() != refrigerator.item() and obj.item() not in helpers
            ],
            cache=colliders,
        )
        add(
            "refrigerator_access",
            appliance_front_clear(refrigerator, obstacles),
            [refrigerator],
        )
    return {
        "room_type": "kitchen",
        "status": "FAIL" if any(check.status == "FAIL" for check in checks) else "PASS",
        "checks": [asdict(check) for check in checks],
    }
