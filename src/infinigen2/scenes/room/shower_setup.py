# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import procfunc as pf

from infinigen2.scenes.placement.polygon_clearance import footprint_inside
from infinigen2.scenes.room.bathroom_setup import (
    bathroom_fixture_clearance,
    bathroom_fixture_front_clear,
)
from infinigen2.scenes.setup_utils import BareMeshResult, retry_place, snap_back_front
from infinigen2.util.scene_cleanup import delete_object


def place_shower(rng, walls, colliders, region):
    ceramic = pf.Material(
        surface=pf.nodes.shader.principled_bsdf(base_color=(0.82, 0.84, 0.85, 1))
    )
    metal = pf.Material(
        surface=pf.nodes.shader.principled_bsdf(
            base_color=(0.44, 0.46, 0.49, 1), metallic=0.8, roughness=0.24
        )
    )

    def block(size, location):
        mesh = pf.ops.primitives.mesh_cube(size=1)
        pf.ops.mesh.transform(mesh, scale=size, location=location)
        pf.ops.object.set_material(mesh, surface=ceramic.surface)
        return mesh

    tray = block((0.78, 0.78, 0.045), (0, 0, 0.025))
    for size, location in (
        ((0.78, 0.025, 0.035), (0, -0.3775, 0.065)),
        ((0.78, 0.025, 0.035), (0, 0.3775, 0.065)),
        ((0.025, 0.73, 0.035), (-0.3775, 0, 0.065)),
        ((0.022, 0.022, 1.10), (-0.34, 0, 1.48)),
    ):
        pf.ops.object.join(tray, block(size, location))
    head = pf.ops.primitives.mesh_cylinder(radius=0.085, depth=0.025)
    pf.ops.object.set_material(head, surface=metal.surface)
    head.item().location = (-0.24, 0, 2.01)
    pf.ops.object.join(tray, head)
    drain = pf.ops.primitives.mesh_cylinder(radius=0.045, depth=0.006)
    pf.ops.object.set_material(drain, surface=metal.surface)
    drain.item().location = (0, 0, 0.050)
    pf.ops.object.join(tray, drain)

    def valid(obj):
        return footprint_inside(region, obj) and bathroom_fixture_front_clear(
            obj, colliders
        )

    placed = (
        retry_place(
            rng,
            BareMeshResult(tray),
            colliders,
            snap_back_front,
            attempts=32,
            parents=walls,
            margin=0.035,
            accept_fn=valid,
        )
        if walls
        else None
    )
    if placed is None:
        delete_object(tray.item())
        return [], []
    tray.item().name = "shower"
    clearance = bathroom_fixture_clearance(tray)
    clearance.item().name = "shower_clearance"
    return [tray], [clearance]
