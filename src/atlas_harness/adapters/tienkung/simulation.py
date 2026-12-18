"""One physics clock for TienKung free-root MuJoCo simulations."""
from __future__ import annotations

from typing import Mapping

import mujoco as mj
import numpy as np

from atlas_harness.core.execution import RobotStateSample
from .controller import CONTROL_DT, LITE_JOINTS, PRO_JOINTS, _check_names, _vector


class TienKungSimulation:
    def _bind_model(self, model, *, substeps: int, pro=None):
        if abs(model.opt.timestep * substeps - CONTROL_DT) > 1e-12:
            raise ValueError('expected one 20 ms control interval')
        self.model, self._substeps, self.pro = model, substeps, pro
        self._names = LITE_JOINTS if pro is None else PRO_JOINTS
        root = model.joint('root')
        base = model.body('Base_link' if pro is None else 'pelvis').id
        # Articulated fixtures have their own joints outside the robot's tree.
        joints = np.flatnonzero(model.body_rootid[model.jnt_bodyid] == base)
        if (root.type[0] != mj.mjtJoint.mjJNT_FREE or root.bodyid[0] != base
                or {model.joint(i).name for i in joints} != {'root', *self._names}):
            raise ValueError('expected a free root and matching TienKung joints')
        self.data = mj.MjData(model)
        self._links = {model.body(i).name: i for i in np.flatnonzero(model.body_rootid == base)}
        self._root_velocity = int(root.dofadr[0])
        self._ctrl, self._active, self._pos, self._vel = [], [], [], []
        for i, name in enumerate(self._names):
            joint = model.joint(name).id
            # The Lite sensors are unnamed. Bind by type and joint, never by offset.
            for kind, addresses in ((mj.mjtSensor.mjSENS_JOINTPOS, self._pos),
                                    (mj.mjtSensor.mjSENS_JOINTVEL, self._vel)):
                sensor = np.flatnonzero((model.sensor_type == kind) & (model.sensor_objid == joint))
                if len(sensor) != 1:
                    raise ValueError(f'expected one {kind.name} for {name}')
                addresses.append(model.sensor_adr[sensor[0]])
            if pro is not None and name in pro.mimic:
                continue
            actuator = np.flatnonzero((model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
                                      & (model.actuator_trnid[:, 0] == joint))
            if len(actuator) != 1:
                raise ValueError(f'expected one actuator for {name}')
            index = int(actuator[0])
            kp = model.actuator_gainprm[index, 0]
            if (model.actuator_biastype[index] != mj.mjtBias.mjBIAS_AFFINE or kp <= 0
                    or model.actuator_biasprm[index, 1] != -kp or model.actuator_gear[index, 0] != 1):
                raise ValueError(f'expected a position actuator for {name}')
            self._ctrl.append(index)
            self._active.append(i)
        if len(self._ctrl) != model.nu:
            raise ValueError('unexpected additional actuators')
        if pro is not None:
            # Walker backprojects individual depth pixels. Multisample depth
            # resolve at silhouettes can place phantom surfaces in free space.
            model.vis.quality.offsamples = 0
            pro.check_model(model)
            self._limits = self.reference_joint_position_limits(self._names)

    def reference_joint_position_limits(self, names) -> np.ndarray:
        if not set(names) <= set(self._names) or len(names) != len(set(names)):
            raise ValueError('expected unique robot joint names')
        return self.model.jnt_range[[self.model.joint(n).id for n in names]].copy()

    def reset_episode(self) -> RobotStateSample:
        mj.mj_resetData(self.model, self.data)
        return self._observe()

    def control_tick(self, targets: Mapping[str, float]) -> RobotStateSample:
        _check_names(targets, self._names, 'robot targets')
        values = _vector([targets[n] for n in self._names], len(self._names), 'robot targets')
        if self.pro is not None:
            self.pro.check_mimic(targets)
            outside = (values < self._limits[:, 0]) | (values > self._limits[:, 1])
            if outside.any():
                raise ValueError(f'Pro target outside joint limits: {self._names[outside.argmax()]}')
        self.data.ctrl[self._ctrl] = values[self._active]
        before = self.data.time
        mj.mj_step(self.model, self.data, nstep=self._substeps)
        if abs(self.data.time - before - CONTROL_DT) > 1e-9:
            raise RuntimeError('unexpected time advance or MuJoCo automatic reset')
        return self._observe()

    def _observe(self) -> RobotStateSample:
        d = self.data
        # Refresh sensors at the new time, including the initial IMU. No integration here.
        mj.mj_forward(self.model, d)
        if not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.sensordata)):
            raise RuntimeError(f'nonfinite robot state at {d.time:.3f} s')
        position = d.sensor('position').data.copy()
        return RobotStateSample(
            sim_time_s=d.time, joint_names=self._names,
            joint_position=d.sensordata[self._pos], joint_velocity=d.sensordata[self._vel],
            root_position_w=position, root_quaternion_wxyz=d.sensor('orientation').data.copy(),
            root_angular_velocity_body=d.sensor('angular-velocity').data.copy(),
            root_linear_velocity_w=d.qvel[self._root_velocity:self._root_velocity+3].copy(),
            body_pose_w={name: (d.xpos[i].copy(), d.xquat[i].copy()) for name, i in self._links.items()},
            fell=bool(position[2] < .8),
        )
