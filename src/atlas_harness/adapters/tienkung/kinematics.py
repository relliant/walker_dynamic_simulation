"""Seven-axis Pro arms. All poses are world metres and wxyz, offsets are in the URDF TCP."""
from __future__ import annotations

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from atlas_harness.core.execution import RobotStateSample
from atlas_harness.core.geometry import normalize_quaternion, quaternion_rotate
from .controller import PRO_JOINTS, _check_names, _vector
from .description import ProDescription
from .drives import pro_gains

AXES = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow_pitch',
        'elbow_yaw', 'wrist_pitch', 'wrist_roll')
ARMS = {side: tuple(f'{axis}_{side[0]}_joint' for axis in AXES) for side in ('left', 'right')}


def tcp_pose(state, arm, offset=(0., 0., 0.)):
    if arm not in ARMS:
        raise ValueError('expected left or right arm')
    xyz, quat = state.body_pose_w[f'{arm}_tcp_link']
    return xyz + quaternion_rotate(quat, _vector(offset, 3, 'TCP offset')), quat.copy()


def rotation_error(target, measured):
    """World rotation vector taking measured orientation to target."""
    return (Rotation.from_quat(np.roll(target, -1)) * Rotation.from_quat(np.roll(measured, -1)).inv()).as_rotvec()


class UnreachablePath(ValueError):
    """A rejected target or discontinuous path before any reference was issued."""


class ProKinematics:
    """Independent, geometry-free copy of the robot. No environment state or integration."""

    def __init__(self, pro: ProDescription):
        robot = ET.parse(pro.urdf).getroot()
        for link in robot.findall('link'):
            for geom in link.findall('visual') + link.findall('collision'):
                link.remove(geom)
        ET.SubElement(ET.SubElement(robot, 'mujoco'), 'compiler', fusestatic='false')
        spec = mj.MjSpec.from_string(ET.tostring(robot, encoding='unicode'))
        spec.body('pelvis').add_freejoint(name='root')
        self.model = m = spec.compile()
        self.data = mj.MjData(m)
        self._index = {name: m.joint(name).qposadr[0] for name in PRO_JOINTS}
        self._q = {side: [self._index[n] for n in names] for side, names in ARMS.items()}
        self._v = {side: [m.joint(n).dofadr[0] for n in names] for side, names in ARMS.items()}
        self._kp = {side: np.array([pro_gains(n)[0] for n in names]) for side, names in ARMS.items()}
        self.limits = {side: np.array([pro.limits[n][:2] for n in names]).T for side, names in ARMS.items()}
        self._tips = {side: m.body(f'{side}_tcp_link').id for side in ARMS}

    def sync(self, state: RobotStateSample):
        _check_names(state.joint_names, PRO_JOINTS, 'Pro feedback')
        root = self.data.joint('root').qpos
        root[:3] = state.root_position_w
        root[3:] = normalize_quaternion(state.root_quaternion_wxyz)
        self.data.qpos[[self._index[n] for n in state.joint_names]] = state.joint_position

    def angles(self, arm):
        return self.data.qpos[self._q[arm]]

    def fk(self, arm, q, offset=(0., 0., 0.)):
        self.data.qpos[self._q[arm]] = _vector(q, 7, 'arm angles')
        mj.mj_kinematics(self.model, self.data)
        body = self._tips[arm]
        r = self.data.xmat[body].reshape(3, 3)
        return self.data.xpos[body] + r @ _vector(offset, 3, 'TCP offset'), self.data.xquat[body].copy()

    def _jacobian(self, arm, point):
        mj.mj_comPos(self.model, self.data)
        jac = np.empty((6, self.model.nv))
        mj.mj_jac(self.model, self.data, jac[:3], jac[3:], point, self._tips[arm])
        return jac[:, self._v[arm]]

    def jacobian(self, arm, q, offset=(0., 0., 0.)):
        return self._jacobian(arm, self.fk(arm, q, offset)[0])

    def servo(self, arm, q):
        """Static equilibrium PD target for q, including the actual hand and root orientation."""
        self.fk(arm, q)
        mj.mj_comPos(self.model, self.data)
        mj.mj_comVel(self.model, self.data)
        mj.mj_rne(self.model, self.data, 0, self.data.qfrc_bias)
        return np.clip(q + self.data.qfrc_bias[self._v[arm]] / self._kp[arm], *self.limits[arm])

    def solve(self, arm, xyz, *, quat=None, offset=(0., 0., 0.), seed=None):
        """Bounded IK with a weak posture cost to keep successive redundant solutions close."""
        xyz = _vector(xyz, 3, 'target')
        if quat is not None:
            quat = normalize_quaternion(_vector(quat, 4, 'target orientation'))
        seed = self.angles(arm) if seed is None else _vector(seed, 7, 'seed')
        seed = np.clip(seed, *self.limits[arm])

        def residual(q):
            point, rotation = self.fk(arm, q, offset)
            error = point - xyz
            if quat is not None:
                error = np.concatenate((error, .2 * rotation_error(rotation, quat)))
            return np.concatenate((error, .002 * (q - seed)))

        def derivative(q):
            point, rotation = self.fk(arm, q, offset)
            jac = self._jacobian(arm, point)
            if quat is None:
                jac = jac[:3]
            else:
                # Inverse SO(3) left Jacobian for log(R(q) R_goal^T).
                delta = rotation_error(rotation, quat)
                angle = np.linalg.norm(delta)
                skew = np.cross(delta, np.eye(3)).T
                k = (1 - .5 * angle / np.tan(.5 * angle)) / angle**2 if angle > 1e-5 else 1/12
                jac[3:] = .2 * (np.eye(3) - .5 * skew + k * skew @ skew) @ jac[3:]
            return np.vstack((jac, .002 * np.eye(7)))

        result = least_squares(residual, seed, jac=derivative, bounds=self.limits[arm], max_nfev=80)
        e = result.fun
        if np.linalg.norm(e[:3]) > .001 or (quat is not None and np.linalg.norm(e[3:6]) > .002):
            raise UnreachablePath(f'{arm} target unreachable from current posture')
        return result.x
