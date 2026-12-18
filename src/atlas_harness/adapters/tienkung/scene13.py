"""Attach a free-root TienKung Lite or Pro to the original Scene13 kitchen."""
from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from atlas_harness.adapters.mujoco.adapter import RobotObservation
from atlas_harness.adapters.mujoco.camera import NativeMuJoCoCameraRenderer
from atlas_harness.adapters.mujoco.rendering import MuJoCoRenderOptions
from atlas_harness.core.geometry import yaw_quaternion
from .controller import CONTROL_DT
from .pro import ProModel
from .simulation import TienKungSimulation

TASKS = {
    'locomanilab_open_fridge_scene13': 'open_fridge',
    'locomanilab_open_drawer_scene13': 'open_drawer',
    'locomanilab_open_oven_scene13': 'open_oven',
}


def _compose(scene_path: Path, xml: Path | ProModel) -> mj.MjModel:
    scene = mj.MjSpec.from_file(str(scene_path.resolve()))
    if isinstance(xml, ProModel):
        robot = xml.make_spec()
        base = robot.body('pelvis')
    else:
        robot = mj.MjSpec.from_file(str(xml.resolve()))
        robot.meshdir = str((xml.resolve().parent / robot.meshdir).resolve()) + '/'
        for geom in robot.geoms:
            if geom.contype or geom.conaffinity:
                geom.group = 4  # Scene13 hides collision proxies in this visual group.
        base = robot.body('Base_link')
        pitch = np.deg2rad(38.)
        base.add_camera(name='robot_rgbd', pos=[.12, 0., .47], fovy=86.,
                        xyaxes=[0., -1., 0., np.sin(pitch), 0., np.cos(pitch)])
    # Attach only the free-root subtree, preserving the kitchen's floor and solver.
    robot.option.solver = scene.option.solver
    robot.option.gravity = scene.option.gravity
    robot.njmax, robot.nconmax = scene.njmax, scene.nconmax
    scene.worldbody.add_frame().attach_body(base, prefix='', suffix='')
    scene.visual.quality.shadowsize = 2048
    return scene.compile()


class Scene13Simulation(TienKungSimulation):
    """Original kitchen geometry, named task reset, private opening/hold evaluation."""

    render_options = MuJoCoRenderOptions(geom_groups=(1, 1, 1, 0, 0, 0))

    def __init__(self, root: Path, task: str, xml: Path | ProModel, *, camera: bool = False):
        if task not in TASKS:
            raise ValueError(f'unknown TienKung kitchen task {task}')
        config = yaml.safe_load((root / 'configs/tasks' / f'{task}.yaml').read_text())
        physics = config['physics']
        if (physics['dt_s'], physics['substeps_per_control_tick'], physics['control_dt_s']) != (.001, 20, CONTROL_DT):
            raise ValueError('expected Scene13 physics at 1 ms × 20')
        scene_path = root / config['required_assets']['scene_mjcf']
        specs = root / config['plugin_config']['native_asset_root'] / 'scenes/ithor_kitchen_task_specs.yaml'
        spec = yaml.safe_load(specs.read_text())['scenes']['FloorPlan13'][TASKS[task]]
        self.instruction = config['instruction']
        model = _compose(scene_path, xml)
        model.opt.timestep = physics['dt_s']
        self._bind_model(model, substeps=physics['substeps_per_control_tick'],
                         pro=xml if isinstance(xml, ProModel) else None)
        # The spec supplies a floor pose. Keep the robot's reset height above it.
        pose = spec['robot_pose']
        root_start = model.joint('root').qposadr[0]
        model.qpos0[root_start:root_start+3] += pose['pos']
        model.qpos0[root_start+3:root_start+7] = yaw_quaternion(pose['yaw'])
        target = model.joint(spec['target_joint'])
        self._target = int(target.qposadr[0])
        self._lower, upper = target.range
        self._travel = upper - self._lower
        if self._travel <= 0 or int(target.type[0]) not in (mj.mjtJoint.mjJNT_SLIDE, mj.mjtJoint.mjJNT_HINGE):
            raise ValueError('expected a bounded drawer or door joint')
        self._initial = self._lower + spec['init_open_fraction'] * self._travel
        self._threshold = spec['success_open_fraction']
        self._hold = spec['hold_seconds']
        self._opened_at = None
        self._capture_each_tick = camera
        self._camera = None

    def reset_episode(self):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[self._target] = self._initial
        self._opened_at = None
        return self._observe()

    def _observe(self):
        state = super()._observe()
        fraction = (self.data.qpos[self._target] - self._lower) / self._travel
        if fraction < self._threshold:
            self._opened_at = None
        elif self._opened_at is None:
            self._opened_at = state.sim_time_s
        if not self._capture_each_tick:
            return state
        return RobotObservation(**vars(state), rgbd=self.capture())

    def capture(self):
        """Render at the current physical state without taking another step."""
        if self._camera is None:
            self._camera = NativeMuJoCoCameraRenderer(self.model, render_options=self.render_options)
        return self._camera.capture(self.model, self.data, frame_id=round(self.data.time / CONTROL_DT),
                                    sim_time_s=self.data.time)

    def evaluate_task_geometry(self):
        passed = self._opened_at is not None and self.data.time - self._opened_at >= self._hold - 1e-12
        return {'status': 'complete', 'geometry_success': bool(passed)}

    def close(self):
        if self._camera is not None:
            self._camera.close()
