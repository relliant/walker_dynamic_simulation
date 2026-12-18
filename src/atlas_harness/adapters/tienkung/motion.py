"""Continuous Pro arm curves in one fixed frame, plus world-frame simulation tracking."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from atlas_harness.core.geometry import normalize_quaternion, slerp
from .controller import _vector
from .drives import pro_gains
from .kinematics import ARMS, UnreachablePath, rotation_error, tcp_pose


@dataclass(frozen=True)
class ArmTarget:
    xyz: tuple[float, float, float]
    quat: tuple[float, float, float, float] | None = None
    offset: tuple[float, float, float] = (0., 0., 0.)


@dataclass(frozen=True)
class Reference:
    q: np.ndarray
    xyz: np.ndarray
    quat: np.ndarray
    offset: np.ndarray
    dq: np.ndarray


def smooth(t):
    return t**3 * (10. + t * (6.*t - 15.))


class ArmCurve:
    """Joint interpolation or sampled Cartesian line in the supplied kinematics frame."""

    def __init__(self, kin, arm, target: ArmTarget, path, gentle, *, angles, start_pose):
        if path not in ('auto', 'line'):
            raise ValueError('expected auto or line path')
        self.arm = arm
        self.offset = _vector(target.offset, 3, 'TCP offset').copy()
        self.xyz = _vector(target.xyz, 3, 'arm target').copy()
        self.quat = None if target.quat is None else normalize_quaternion(_vector(target.quat, 4, 'wxyz'))
        start, orientation = start_pose
        distance = np.linalg.norm(self.xyz - start)
        if distance > 2 * (1. + np.linalg.norm(self.offset)):
            raise UnreachablePath(f'{arm} target unreachable')
        turn = 0. if self.quat is None else np.linalg.norm(rotation_error(self.quat, orientation))
        segments = max(1, math.ceil(distance / .012), math.ceil(turn / .1)) if path == 'line' else 1
        qs = [angles]
        for t in np.linspace(0., 1., segments + 1)[1:]:
            goal = start + t * (self.xyz - start)
            quat = None if self.quat is None else slerp(orientation, self.quat, t)
            q = kin.solve(arm, goal, quat=quat, offset=self.offset, seed=qs[-1])
            if path == 'line' and np.max(np.abs(q - qs[-1])) > .45:
                raise UnreachablePath('discontinuous IK along Cartesian line')
            qs.append(q)
        self.curve = PchipInterpolator(np.linspace(0., 1., len(qs)), qs)
        self.rate = self.curve.derivative()
        # Peak quintic time-scaling derivative is 1.875. Include all seven axes.
        speed = np.max(np.abs(self.rate(np.linspace(0, 1, 4 * segments + 1))))
        self.seconds = max(.4, 1.875 * max(speed / 1.25, distance / .28, turn / 1.8))
        if gentle:
            self.seconds *= 2.

    def reference(self, kin, t, duration):
        u = smooth(t)
        q = self.curve(u)
        dq = self.rate(u) * (30 * t**2 * (1. - t)**2 / duration)
        xyz, quat = kin.fk(self.arm, q, self.offset)
        return Reference(q, xyz, quat, self.offset, dq)


class ArmPath(ArmCurve):
    """World-frame path from full simulation feedback, including the measured TCP."""

    def __init__(self, kin, state, arm, target: ArmTarget, path, gentle):
        start_pose = tcp_pose(state, arm, target.offset)
        kin.sync(state)
        super().__init__(kin, arm, target, path, gentle, angles=kin.angles(arm), start_pose=start_pose)

    def result(self, state):
        xyz, quat = tcp_pose(state, self.arm, self.offset)
        lag = float(np.linalg.norm(self.xyz - xyz) * 1000.)
        angle = None if self.quat is None else float(np.linalg.norm(rotation_error(self.quat, quat)))
        return dict(at=xyz.tolist(), quat=quat.tolist(), lag_mm=lag, angle_rad=angle,
                    reached=lag <= 5. and (angle is None or angle <= .035))


def track(kin, arm, ref: Reference):
    """Correct for base motion at the reference pose, keeping contact compliance in the PD."""
    point, quat = kin.fk(arm, ref.q, ref.offset)
    error = np.concatenate((ref.xyz - point, rotation_error(ref.quat, quat)))
    jac = kin.jacobian(arm, ref.q, ref.offset)
    delta = jac.T @ np.linalg.solve(jac @ jac.T + .015**2 * np.eye(6), error)
    q = np.clip(ref.q + np.clip(delta, -.12, .12), *kin.limits[arm])
    # Velocity feed-forward cancels the damping torque on a moving reference.
    lag = np.array([kd/kp for kp, kd in map(pro_gains, ARMS[arm])])
    return np.clip(kin.servo(arm, q) + lag * ref.dq, *kin.limits[arm])
