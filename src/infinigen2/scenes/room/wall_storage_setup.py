# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Alexander Raistrick

import functools
import logging
from collections.abc import Callable
from typing import NamedTuple

import procfunc as pf

from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.placement.culling import keep_non_colliding
from infinigen2.scenes.setup_utils import (
    MeshResult,
    back_face_grounded,
    retry_place,
    snap_back_front,
    standalone_wall_planes,
    storage_object_rand,
)

__all__ = ["WallStorageSetupResult", "wall_storage_setup_rand"]

logger = logging.getLogger(__name__)


class WallStorageSetupResult(NamedTuple):
    storage: list[MeshResult]
    all_objects: list[pf.MeshObject]
    colliders: ccol.CollisionSet
    storage_containers: list[pf.MeshObject]
    supports: list[pf.MeshObject]
    storages: list[pf.MeshObject]


@pf.tracer.grammar
def wall_storage_setup_rand(
    rng: pf.RNG,
    wall_planes: list[pf.MeshObject] | None = None,
    colliders: ccol.CollisionSet | None = None,
    accept_layout: Callable[[pf.MeshObject, list[pf.MeshObject]], bool] | None = None,
) -> WallStorageSetupResult:
    standalone_walls: list[pf.MeshObject] = []
    if wall_planes is None:
        wall_planes = standalone_wall_planes()
        standalone_walls = wall_planes
    if colliders is None:
        colliders = ccol.collision_set(wall_planes)
    elif standalone_walls:
        colliders = ccol.collision_set(
            colliders.objs + standalone_walls,
            cache=colliders,
        )

    n = pf.random.randint(rng, 4, 10)
    rngs = rng.spawn(n)
    storage = [storage_object_rand(rngs[i]) for i in range(n)]
    wall_margins = [pf.random.uniform(rngs[i], 0.03, 0.10) for i in range(n)]
    wall_colliders = ccol.collision_set(wall_planes)
    placed_storage = []
    accepted_meshes = []
    for i in range(n):
        grounded = functools.partial(
            back_face_grounded,
            colliders=wall_colliders,
            margin=wall_margins[i],
        )
        accept = grounded
        if accept_layout is not None:

            def accept_candidate(obj: pf.MeshObject, wall_check=grounded) -> bool:
                return wall_check(obj) and accept_layout(obj, accepted_meshes)

            accept = accept_candidate
        storage_obj = retry_place(
            rngs[i],
            storage[i],
            colliders,
            snap_back_front,
            attempts=32,
            parents=wall_planes,
            margin=wall_margins[i],
            accept_fn=accept,
        )
        if accept_layout is None:
            placed_storage.append(storage_obj)
        elif storage_obj is not None:
            placed_storage.append(storage_obj)
            accepted_meshes.append(storage_obj.mesh)
            colliders = ccol.collision_set(
                [*colliders.objs, storage_obj.mesh], cache=colliders
            )
    if accept_layout is None:
        storage_objects, colliders = keep_non_colliding(placed_storage, colliders)
    else:
        storage_objects = placed_storage
    if not storage_objects and storage[0].mesh.item().get("infinigen_custom_asset") == "storage":
        # Search every wall at fixed fractions, retaining collision and access checks.
        candidate = storage[0]
        for wall in wall_planes:
            for fraction in (0.5, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.05, 0.95):
                snap_back_front(rngs[0], candidate, parents=[wall], placement=fraction, margin=0.05)
                if ccol.intersection_test(colliders, candidate.mesh):
                    continue
                if not back_face_grounded(candidate.mesh, wall_colliders, margin=0.05):
                    continue
                if accept_layout is not None and not accept_layout(candidate.mesh, []):
                    continue
                storage_objects = [candidate]
                colliders = ccol.collision_set([*colliders.objs, candidate.mesh], cache=colliders)
                break
            if storage_objects:
                break
        logger.info("Required storage fallback placed: %d", len(storage_objects))
    logger.info(f"Placed {len(storage_objects)} storage objects out of {n} attempts")
    all_objects = standalone_walls + [r.mesh for r in storage_objects]
    storage_meshes = [r.mesh for r in storage_objects]
    return WallStorageSetupResult(
        storage=storage_objects,
        all_objects=all_objects,
        colliders=colliders,
        storage_containers=storage_meshes,
        supports=storage_meshes,
        storages=storage_meshes,
    )
