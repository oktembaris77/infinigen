# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import numpy as np
import procfunc as pf

from infinigen2.objects.storage import storage_cabinet_with_door
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.polygon_clearance import footprint_inside
from infinigen2.scenes.room.bathroom_setup import bathroom_fixture_front_clear
from infinigen2.scenes.setup_utils import (
    BareMeshResult,
    bbox_face_grounded,
    retry_place,
    snap_back_front,
)


def refrigerator() -> pf.MeshObject:
    material = pf.Material(
        surface=pf.nodes.shader.principled_bsdf(
            base_color=(0.38, 0.40, 0.42, 1), metallic=0.65, roughness=0.26
        )
    )
    mesh = storage_cabinet_with_door(
        dimensions=pf.Vector((0.65, 0.60, 1.78)), frame_material=material
    ).mesh
    mesh.item().name = "refrigerator"
    return mesh


def cooktop() -> pf.MeshObject:
    plate = pf.ops.primitives.mesh_cube(size=1.0)
    pf.ops.mesh.transform(plate, scale=(0.48, 0.55, 0.024))
    glass = pf.Material(
        surface=pf.nodes.shader.principled_bsdf(
            base_color=(0.015, 0.015, 0.015, 1), roughness=0.20
        )
    )
    pf.ops.object.set_material(plate, surface=glass.surface)
    metal = pf.Material(
        surface=pf.nodes.shader.principled_bsdf(
            base_color=(0.12, 0.13, 0.14, 1), metallic=0.75, roughness=0.35
        )
    )
    for x in (-0.11, 0.10):
        for y in (-0.13, 0.13):
            burner = pf.ops.primitives.mesh_cylinder(radius=0.085, depth=0.009)
            pf.ops.object.set_material(burner, surface=metal.surface)
            burner.item().location = (x, y, 0.016)
            pf.ops.object.join(plate, burner)
    plate.item().name = "cooktop"
    return plate


def appliance_front_clear(
    appliance: pf.MeshObject, obstacles: ccol.CollisionSet
) -> bool:
    return bathroom_fixture_front_clear(
        appliance, obstacles, probe_size=0.60, probe_height=1.5
    )


def counter_work_area_clear(appliance, counter, obstacles):
    from mathutils import Vector

    counter_matrix = counter.item().matrix_world
    lo, hi = pf.ops.attr.bbox_min_max(counter, global_coords=False)
    work_lo, work_hi = pf.ops.attr.bbox_min_max(appliance, global_coords=False)
    target = appliance.item().matrix_world @ Vector((work_lo + work_hi) / 2)
    local = counter_matrix.inverted() @ target
    center = counter_matrix @ Vector((hi[0] + 0.38, local.y, 0.0))
    transform = np.asarray(counter_matrix, dtype=float).copy()
    transform[:3, 3] = (center.x, center.y, 0.76)
    return not ccol.box_intersection_test(obstacles, transform, (0.60, 0.60, 1.50))


def supported_cooktop(
    appliance: pf.MeshObject, countertop: pf.MeshObject, cache: ccol.CollisionSet
) -> bool:
    support = ccol.collision_set([countertop], cache=cache)
    return bbox_face_grounded(appliance, support, "bottom", 0.015)


def place_appliances(rng, counters, walls, colliders, region):
    cook_rng, fridge_rng = rng.spawn(2)
    hob = BareMeshResult(cooktop())
    plate = hob.mesh.item()
    fitted_hobs = []
    for counter in counters:
        lo, hi = pf.ops.attr.bbox_min_max(counter, global_coords=False)
        if hi[0] - lo[0] < 0.48 or hi[1] - lo[1] < 0.57:
            continue
        rotation = counter.item().matrix_world.to_quaternion()
        for fraction in cook_rng.permutation([0.5, 0.23, 0.77, 0.35, 0.65]):
            center_y = lo[1] + 0.285 + fraction * (hi[1] - lo[1] - 0.57)
            plate.rotation_euler = rotation.to_euler()
            plate.location = counter.item().matrix_world @ pf.Vector(
                ((lo[0] + hi[0]) / 2, center_y, hi[2] + 0.014)
            )
            if not ccol.intersection_test(colliders, hob.mesh) and supported_cooktop(
                hob.mesh, counter, colliders
            ):
                plate["infinigen_support_name"] = counter.item().name
                fitted_hobs.append(hob.mesh)
                break
        if fitted_hobs:
            break

    fridge = BareMeshResult(refrigerator())
    placed = (
        retry_place(
            fridge_rng,
            fridge,
            colliders,
            snap_back_front,
            attempts=32,
            parents=walls,
            margin=0.04,
            accept_fn=lambda obj: (
                footprint_inside(region, obj) and appliance_front_clear(obj, colliders)
            ),
        )
        if walls
        else None
    )
    return fitted_hobs, [placed.mesh] if placed is not None else []
