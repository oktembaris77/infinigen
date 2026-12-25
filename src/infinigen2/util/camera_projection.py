# Copyright (C) 2023, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors:
# - Lahav Lipson, Lingjie Mei: original camera matrices
# - Alex Raistrick: refactor,

import logging

import bpy
import numpy as np
import procfunc as pf
from mathutils import Matrix

logger = logging.getLogger(__name__)


def adjust_camera_sensor(camera: pf.CameraObject):
    W = bpy.context.scene.render.resolution_x
    H = bpy.context.scene.render.resolution_y
    sensor_width = 18 * (W / H)
    assert sensor_width.is_integer(), (18, W, H)

    data = camera.item().data
    data.sensor_height = 18
    data.sensor_width = int(sensor_width)


def bpy_resolution() -> tuple[int, int]:
    percentage = bpy.context.scene.render.resolution_percentage
    if percentage != 100:
        raise ValueError(
            f"resolution_percentage must be 100; got {percentage} (non-100 breaks camera projection)"
        )
    return (
        bpy.context.scene.render.resolution_x,
        bpy.context.scene.render.resolution_y,
    )


def get_calibration_matrix_K_from_blender(camera: pf.CameraObject) -> Matrix:
    """Convert the Blender perspective view frame to top-left-origin pixel coordinates."""
    width, height = bpy_resolution()
    data = camera.item().data
    if data.type != "PERSP":
        raise ValueError("A perspective camera is required for a pinhole calibration matrix")

    frame = data.view_frame(scene=bpy.context.scene)
    left = min(corner.x / -corner.z for corner in frame)
    right = max(corner.x / -corner.z for corner in frame)
    bottom = min(corner.y / -corner.z for corner in frame)
    top = max(corner.y / -corner.z for corner in frame)

    pixels_per_x = width / (right - left)
    pixels_per_y = height / (top - bottom)
    return Matrix(
        (
            (pixels_per_x, 0, -left * pixels_per_x),
            (0, pixels_per_y, top * pixels_per_y),
            (0, 0, 1),
        )
    )


# Returns camera rotation and translation matrices from Blender.


def get_3x4_RT_matrix_from_blender(
    camera: pf.CameraObject,
) -> np.ndarray:
    """
    Get camera rotation and translation matrices from Blender.

    We return a camera matrix in the usual computer vision convention: +x is horizontal, +y is down, +z is forward.

    This is different than blender's camera typical convention, which is +x is horizontal, +y is up, -z is forward.

    Args:
        camera: Blender camera object

    Returns:
        RT: 3x4 camera matrix
    """

    blender_convention_to_compvis = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))

    location, rotation = camera.item().matrix_world.decompose()[0:2]
    R_world2bcam = rotation.to_matrix().transposed()

    T_world2bcam = -1 * R_world2bcam @ location

    R_world2cv = blender_convention_to_compvis @ R_world2bcam
    T_world2cv = blender_convention_to_compvis @ T_world2bcam

    RT = Matrix(
        (
            R_world2cv[0][:] + (T_world2cv[0],),
            R_world2cv[1][:] + (T_world2cv[1],),
            R_world2cv[2][:] + (T_world2cv[2],),
        )
    )
    return RT


def get_3x4_P_matrix_from_blender(cam):
    K = get_calibration_matrix_K_from_blender(cam)
    RT = get_3x4_RT_matrix_from_blender(cam)
    K = np.array(K)
    RT = np.array(RT)
    return K @ RT, K, RT


def project_points(
    camera: pf.CameraObject,
    points_N3: np.ndarray,
) -> np.ndarray:
    """
    Project points onto the camera image plane.
    """

    P, K, RT = get_3x4_P_matrix_from_blender(camera)

    points_hom_N4 = np.concatenate([points_N3, np.ones((len(points_N3), 1))], -1)
    projected = points_hom_N4 @ np.array(P).T
    assert projected.shape == (len(points_N3), 3)

    projected[:, :2] /= projected[:, [-1]]
    return projected


def project_points_from_parameters(
    points_N3: np.ndarray, K: np.ndarray, camera_to_world: np.ndarray
) -> np.ndarray:
    """Project world points using K and an OpenCV-convention camera pose."""
    world_to_camera = np.linalg.inv(camera_to_world)
    points_hom_N4 = np.concatenate([points_N3, np.ones((len(points_N3), 1))], -1)
    camera_points = points_hom_N4 @ world_to_camera.T
    projected = camera_points[:, :3] @ K.T
    projected[:, :2] /= projected[:, [-1]]
    projected[:, 2] = camera_points[:, 2]
    return projected


def is_projection_within_image(
    projected: np.ndarray,
    resolution: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Check if the projection is within the image.
    """
    u, v, d = projected.T

    if resolution is None:
        resolution = (
            bpy.context.scene.render.resolution_x,
            bpy.context.scene.render.resolution_y,
        )

    res = (
        (u >= 0)  # comment so ruff doesnt collapse this block
        * (u < resolution[0])
        * (v >= 0)
        * (v < resolution[1])
        * (d > 0)
    )
    return res


def get_camera_parameters(
    camera: pf.CameraObject,
    frame: int | None = None,
    use_dof: bool | None = False,
) -> dict:
    if frame is not None:
        bpy.context.scene.frame_set(frame)
    if use_dof is not None:
        camera.item().data.dof.use_dof = use_dof
    K = get_calibration_matrix_K_from_blender(camera)
    T = np.asarray(camera.item().matrix_world, dtype=np.float64) @ np.diag(
        (1.0, -1.0, -1.0, 1.0)
    )
    HW = np.array(
        (
            bpy.context.scene.render.resolution_y,
            bpy.context.scene.render.resolution_x,
        )
    )
    return {"K": np.asarray(K, dtype=np.float64), "T": T, "HW": HW}
