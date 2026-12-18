"""Synchronous MuJoCo RGB-D capture boundary.

The renderer supplied here must return metric depth on the optical +Z axis.  This
keeps MuJoCo's renderer-specific depth-buffer conversion out of the control
adapter and prevents treating ray distance or a z-buffer as camera depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from .rendering import MuJoCoRenderOptions


@dataclass(frozen=True)
class RgbdSnapshot:
    frame_id: int
    sim_time_s: float
    rgb: np.ndarray
    distance_to_image_plane: np.ndarray
    intrinsic_matrix: np.ndarray
    camera_position_w: np.ndarray
    # Optical/ROS camera frame: +Z forward, +X right, +Y down, wxyz.
    camera_quaternion_ros_wxyz: np.ndarray


class MuJoCoCameraRenderer:
    """Adapt explicit synchronized renderer callbacks to the observation contract."""

    def __init__(self, *, render_rgb: Callable, render_optical_depth_m: Callable,
                 intrinsic_matrix: np.ndarray, camera_pose_ros: Callable):
        if not callable(render_rgb) or not callable(render_optical_depth_m) or not callable(camera_pose_ros):
            raise TypeError("camera renderer callbacks must be callable")
        intrinsic = np.asarray(intrinsic_matrix, dtype=float)
        if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
            raise ValueError("intrinsic_matrix must be a finite 3x3 matrix")
        self._render_rgb = render_rgb
        self._render_depth = render_optical_depth_m
        self._intrinsic = intrinsic.copy()
        self._camera_pose_ros = camera_pose_ros

    def capture(self, model, data, *, frame_id: int, sim_time_s: float) -> RgbdSnapshot:
        return _snapshot(frame_id, sim_time_s, self._render_rgb(model, data),
                         self._render_depth(model, data), self._intrinsic,
                         *self._camera_pose_ros(model, data))


class NativeMuJoCoCameraRenderer:
    """Native 640×480 MuJoCo RGB-D renderer with an explicit ROS optical pose.

    MuJoCo's depth-rendering mode returns metric depth along the OpenGL camera
    forward axis.  MuJoCo camera axes are OpenGL (+X right, +Y up, -Z forward),
    so the camera pose is converted to ROS optical (+X right, +Y down, +Z
    forward) with ``diag(1, -1, -1)``.  Renderer construction is deliberately
    lazy and therefore occurs only after the selected backend has imported
    MuJoCo and created a native model.
    """

    WIDTH, HEIGHT = 640, 480

    def __init__(self, model, *, camera_name: str = "robot_rgbd", camera_config=None,
                 focal_length_px: float | None = None, mj_module=None,
                 render_options: MuJoCoRenderOptions | None = None):
        self._mj = _load_mujoco() if mj_module is None else mj_module
        self.render_options = MuJoCoRenderOptions() if render_options is None else render_options
        self._scene_option = self.render_options.make_scene_option(self._mj)
        if camera_config is not None:
            if not isinstance(camera_config, Mapping):
                raise TypeError("camera_config must be a mapping when provided")
            required = {"width", "height", "focal_length", "horizontal_aperture", "offset", "convention"}
            missing = required - set(camera_config)
            if missing:
                raise ValueError(f"camera_config missing required fields: {sorted(missing)}")
            if camera_config["width"] != self.WIDTH or camera_config["height"] != self.HEIGHT:
                raise ValueError("MuJoCo RGB-D adapter requires configured 640x480 capture")
            if camera_config["convention"] != "ros":
                raise ValueError("MuJoCo RGB-D camera must use ROS optical convention")
            offset = camera_config["offset"]
            if not isinstance(offset, Mapping) or not {"xyz_m", "quat_wxyz"}.issubset(offset):
                raise ValueError("camera offset must provide xyz_m and quat_wxyz")
            if (np.asarray(offset["xyz_m"], dtype=float).shape != (3,)
                    or not np.all(np.isfinite(offset["xyz_m"]))):
                raise ValueError("camera offset xyz_m must be finite XYZ")
            _unit_wxyz(offset["quat_wxyz"])
            aperture_mm = camera_config["horizontal_aperture"]
            focal_mm = camera_config["focal_length"]
            if not (isinstance(focal_mm, (int, float)) and isinstance(aperture_mm, (int, float))
                    and np.isfinite(focal_mm) and np.isfinite(aperture_mm) and focal_mm > 0 and aperture_mm > 0):
                raise ValueError("camera focal_length and horizontal_aperture must be finite positive values")
            inferred_focal = self.WIDTH * float(focal_mm) / float(aperture_mm)
            if focal_length_px is not None and not np.isclose(focal_length_px, inferred_focal, rtol=0, atol=1e-9):
                raise ValueError("requested focal length conflicts with camera physical configuration")
            focal_length_px = inferred_focal
        camera_id = int(self._mj.mj_name2id(model, self._mj.mjtObj.mjOBJ_CAMERA, camera_name))
        if camera_id < 0:
            raise ValueError(f"unknown MuJoCo camera: {camera_name}")
        fovy = float(model.cam_fovy[camera_id])
        if not np.isfinite(fovy) or not 0 < fovy < 180:
            raise ValueError("MuJoCo camera must have finite fovy in (0, 180) degrees")
        _require_perspective_camera(model, self._mj, camera_id)
        fovy_focal = self.HEIGHT / (2.0 * np.tan(np.deg2rad(fovy) / 2.0))
        sensor_size = intrinsic_physical = None
        try:
            sensor_size = np.asarray(model.cam_sensorsize[camera_id], dtype=float)
            intrinsic_physical = np.asarray(model.cam_intrinsic[camera_id], dtype=float)
        except AttributeError:
            pass
        if sensor_size is not None and (sensor_size.shape != (2,) or not np.all(np.isfinite(sensor_size))
                                        or np.any(sensor_size < 0)):
            raise ValueError("invalid native camera sensor size")
        if intrinsic_physical is not None and (intrinsic_physical.shape != (4,)
                                               or not np.all(np.isfinite(intrinsic_physical))):
            raise ValueError("invalid native camera intrinsic parameters")
        physical_available = (sensor_size is not None and intrinsic_physical is not None
                              and sensor_size.shape == (2,) and intrinsic_physical.shape == (4,)
                              and np.all(np.isfinite(sensor_size)) and np.all(np.isfinite(intrinsic_physical))
                              and np.all(sensor_size > 0) and np.all(intrinsic_physical[:2] > 0))
        if physical_available:
            fx = self.WIDTH * intrinsic_physical[0] / sensor_size[0]
            fy = self.HEIGHT * intrinsic_physical[1] / sensor_size[1]
            cx = self.WIDTH * (.5 + intrinsic_physical[2] / sensor_size[0])
            cy = self.HEIGHT * (.5 + intrinsic_physical[3] / sensor_size[1])
            if (not np.isclose(fx, fy, rtol=0, atol=1e-4)
                    or not np.isclose(cx, self.WIDTH / 2., rtol=0, atol=1e-4)
                    or not np.isclose(cy, self.HEIGHT / 2., rtol=0, atol=1e-4)):
                raise ValueError("asymmetric or off-center MuJoCo camera optics are unsupported")
            if not np.isclose(fy, fovy_focal, rtol=0, atol=1e-4):
                raise ValueError("MuJoCo camera fovy conflicts with physical intrinsic projection")
        else:
            # Standard MJCF cameras often leave physical sensor fields as zero.
            # Their finite perspective fovy is still a native projection definition.
            fx = fy = fovy_focal
            cx, cy = self.WIDTH / 2., self.HEIGHT / 2.
        if focal_length_px is not None and (not np.isfinite(focal_length_px) or not np.isclose(focal_length_px, fx, rtol=0, atol=1e-4)):
            raise ValueError("requested focal length does not match MuJoCo camera projection")
        self._camera_id = camera_id
        self._intrinsic = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        self._renderer = self._mj.Renderer(model, height=self.HEIGHT, width=self.WIDTH)
        self._closed = False

    def capture(self, model, data, *, frame_id: int, sim_time_s: float) -> RgbdSnapshot:
        if self._closed:
            raise RuntimeError("native MuJoCo camera renderer is closed")
        self._renderer.update_scene(data, camera=self._camera_id, scene_option=self._scene_option)
        self._renderer.disable_depth_rendering()
        rgb = self._renderer.render()
        self._renderer.enable_depth_rendering()
        optical_depth = self._renderer.render()
        self._renderer.disable_depth_rendering()
        position = np.asarray(data.cam_xpos[self._camera_id], dtype=float)
        opengl_rotation_w = np.asarray(data.cam_xmat[self._camera_id], dtype=float).reshape(3, 3)
        ros_rotation_w = opengl_rotation_w @ np.diag((1., -1., -1.))
        return _snapshot(frame_id, sim_time_s, rgb, optical_depth, self._intrinsic, position,
                         _rotation_to_wxyz(ros_rotation_w))

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._renderer.close()


def _snapshot(frame_id, sim_time_s, rgb, depth, intrinsic, position, quaternion) -> RgbdSnapshot:
    rgb = np.asarray(rgb)
    depth = np.asarray(depth, dtype=float)
    position = np.asarray(position, dtype=float)
    intrinsic = np.asarray(intrinsic, dtype=float)
    quaternion = _unit_wxyz(quaternion)
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise RuntimeError(f"camera RGB must be uint8 640x480x3, got {rgb.shape}/{rgb.dtype}")
    # Far-plane pixels can be finite at the renderer clipping plane; they are
    # retained, never replaced by fabricated depth values.
    if depth.shape != (480, 640) or not np.all(np.isfinite(depth)) or np.any(depth <= 0):
        raise RuntimeError("camera depth must be finite positive metric optical-Z at 640x480")
    if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
        raise RuntimeError("camera intrinsics must be finite 3x3")
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise RuntimeError("camera position must be finite world XYZ")
    return RgbdSnapshot(int(frame_id), float(sim_time_s), rgb.copy(), depth.copy(), intrinsic.copy(),
                        position.copy(), quaternion)


def _require_perspective_camera(model, mujoco, camera_id: int) -> None:
    """Accept MuJoCo 3.13's projection enum and the legacy 3.3 field."""
    if hasattr(model, "cam_projection"):
        projection = int(model.cam_projection[camera_id])
        perspective = int(mujoco.mjtProjection.mjPROJ_PERSPECTIVE)
        if projection != perspective:
            raise ValueError("orthographic MuJoCo cameras are unsupported for RGB-D projection")
        return
    if hasattr(model, "cam_orthographic"):
        if bool(model.cam_orthographic[camera_id]):
            raise ValueError("orthographic MuJoCo cameras are unsupported for RGB-D projection")
        return
    raise ValueError("MuJoCo model does not expose a camera projection representation")


def _load_mujoco():
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError("MuJoCo camera renderer selected but mujoco is not installed") from exc
    return mujoco


def _unit_wxyz(value) -> np.ndarray:
    quaternion = np.asarray(value, dtype=float)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise RuntimeError("camera quaternion must be finite wxyz")
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= np.finfo(float).eps:
        raise RuntimeError("camera quaternion must have nonzero norm")
    return quaternion / norm


def _rotation_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)) or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(matrix), 1., atol=1e-6):
        raise RuntimeError("camera rotation must be a finite proper rotation")
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        return _unit_wxyz((.25 * scale, (matrix[2, 1] - matrix[1, 2]) / scale,
                           (matrix[0, 2] - matrix[2, 0]) / scale, (matrix[1, 0] - matrix[0, 1]) / scale))
    index = int(np.argmax(np.diag(matrix)))
    next_index, last_index = (index + 1) % 3, (index + 2) % 3
    scale = 2.0 * np.sqrt(1.0 + matrix[index, index] - matrix[next_index, next_index] - matrix[last_index, last_index])
    quaternion_xyzw = np.zeros(4)
    quaternion_xyzw[index] = .25 * scale
    quaternion_xyzw[3] = (matrix[last_index, next_index] - matrix[next_index, last_index]) / scale
    quaternion_xyzw[next_index] = (matrix[next_index, index] + matrix[index, next_index]) / scale
    quaternion_xyzw[last_index] = (matrix[last_index, index] + matrix[index, last_index]) / scale
    return _unit_wxyz(quaternion_xyzw[[3, 0, 1, 2]])
