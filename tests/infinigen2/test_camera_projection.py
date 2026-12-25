"""Cross-check camera projection against Blender."""

from types import SimpleNamespace

import bpy
import numpy as np
import pytest
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from infinigen2.util.camera_projection import project_points


@pytest.mark.parametrize(
    "fit, resolution, pixel_aspect, shift",
    [
        ("AUTO", (640, 360), (1, 1), (0, 0)),
        ("AUTO", (360, 640), (1, 1), (0, 0)),
        ("VERTICAL", (640, 360), (2, 1), (0.1, -0.05)),
        ("HORIZONTAL", (360, 640), (1, 2), (-0.12, 0.08)),
    ],
)
def test_project_points_matches_blender(fit, resolution, pixel_aspect, shift):
    scene = bpy.context.scene
    render = scene.render
    old = (
        render.resolution_x, render.resolution_y, render.resolution_percentage,
        render.pixel_aspect_x, render.pixel_aspect_y,
    )
    data = bpy.data.cameras.new("projection_test")
    camera = bpy.data.objects.new("projection_test", data)
    try:
        scene.collection.objects.link(camera)
        render.resolution_x, render.resolution_y = resolution
        render.resolution_percentage = 100
        render.pixel_aspect_x, render.pixel_aspect_y = pixel_aspect
        data.sensor_fit = fit
        data.shift_x, data.shift_y = shift
        camera.location = (1, 2, 3)
        camera.rotation_euler = (0.2, 0.3, -0.1)
        bpy.context.view_layer.update()
        local_points = ((0, 0, -2), (0.2, 0.1, -3), (-0.3, -0.2, -4))
        points = [camera.matrix_world @ Vector(p) for p in local_points]
        expected = []
        for point in points:
            view = world_to_camera_view(scene, camera, point)
            expected.append((view.x * resolution[0], (1 - view.y) * resolution[1], view.z))
        actual = project_points(SimpleNamespace(item=lambda: camera), np.asarray(points))
        np.testing.assert_allclose(actual, expected, atol=1e-3)
    finally:
        (
            render.resolution_x, render.resolution_y, render.resolution_percentage,
            render.pixel_aspect_x, render.pixel_aspect_y,
        ) = old
        bpy.data.objects.remove(camera, do_unlink=True)
        bpy.data.cameras.remove(data)
