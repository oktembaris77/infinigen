# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Alexander Raistrick

import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, NamedTuple, cast

import bpy
import numpy as np
import procfunc as pf

from infinigen2 import generate
from infinigen2.scenes.placement import collision as ccol


class ObjectResult(NamedTuple):
    mesh: pf.MeshObject


class SceneResult(NamedTuple):
    all_objects: list[pf.MeshObject]
    cameras: list[pf.CameraObject]
    lights: list[pf.LightObject]
    colliders: ccol.CollisionSet


def cube_rand(rng: np.random.Generator) -> ObjectResult:
    mesh = pf.ops.primitives.mesh_cube(size=1.0)
    pf.ops.modifier.subdivide_surface(mesh, levels=1, _skip_apply=True)
    return ObjectResult(mesh=mesh)


def scene_with_collider_rand(rng: np.random.Generator) -> SceneResult:
    del rng
    visible = pf.ops.primitives.mesh_cube(size=1.0)
    visible.item().name = "visible"
    collider = pf.ops.primitives.mesh_cube(size=1.0)
    collider.item().name = "collider_only"
    stray = pf.ops.primitives.mesh_cube(size=1.0)
    stray.item().name = "stray"
    colliders = ccol.collision_set([visible, collider])
    return SceneResult([visible], [], [], colliders)


def test_execute_generators_reports_subdivision_triangles(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    generators: list[tuple[str, str, Callable[..., Any]]] = [
        ("cube_rand", "Object", cube_rand)
    ]

    result = cast(
        dict[str, Any], generate.execute_generators(tmp_path, generators, rng, {})
    )

    assert result["base_tris"] == 12
    assert result["subdiv_tris"] == 48


def test_execute_generators_preserves_hidden_collider_only_objects(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    generators: list[tuple[str, str, Callable[..., Any]]] = [
        ("scene_with_collider_rand", "Scene", scene_with_collider_rand)
    ]

    result = cast(
        dict[str, Any], generate.execute_generators(tmp_path, generators, rng, {})
    )

    collider = result["colliders"].objs[1]
    assert collider.item().name == "collider_only"
    assert collider.item().hide_render
    assert not result["objects"][0].item().hide_render
    assert "stray" not in bpy.data.objects


def test_generate_import_exits_normally() -> None:
    # The pytest process skips bpy teardown. A fresh interpreter exercises it.
    subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", "import infinigen2.generate"],
        check=True,
    )


def test_scene_object_identity_preserves_collider_queries(
    rng: np.random.Generator,
) -> None:
    scene = scene_with_collider_rand(rng)
    visible, collider = scene.colliders.objs
    child = pf.ops.primitives.mesh_cube(size=1.0)
    child.item().name = "visible_child"
    child.item().parent = visible.item()
    visible.item().pass_index = 7
    probe = pf.ops.primitives.mesh_cube(size=0.5)
    visible.item().location.x = 5.0
    probe.item().location.x = 0.5

    data = {
        "objects": [visible],
        "colliders": scene.colliders,
        "semantic_objects": {"sofa": [visible]},
    }
    assert ccol.intersection_test(scene.colliders, probe)
    records = generate._record_scene_object_identity(data)
    generate._hide_collider_viewport(data)

    by_name = {record["object_name"]: record for record in records}
    assert set(by_name) == {"visible", "visible_child", "collider_only"}
    assert by_name["visible"]["category"] == "sofa"
    assert by_name["visible"]["is_collider"]
    assert not by_name["visible"]["collider_only"]
    assert by_name["visible_child"]["category"] == "sofa"
    assert by_name["collider_only"]["category"] == "collider"
    assert by_name["collider_only"]["collider_only"]
    assert len({record["instance_id"] for record in records}) == len(records)
    assert generate._record_scene_object_identity(data) == records
    assert visible.item()["infinigen_instance_id"] == by_name["visible"]["instance_id"]
    assert visible.item().pass_index == 7
    assert not visible.item().hide_get()
    assert not visible.item().hide_render
    assert collider.item().hide_get()
    assert collider.item().hide_render
    assert ccol.intersection_test(scene.colliders, probe)
