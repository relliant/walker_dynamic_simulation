"""Named TienKung feedback and absolute position targets at 50 Hz."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np

from atlas_harness.core.execution import ControlCommand, RobotStateSample
from atlas_harness.core.geometry import quaternion_conjugate, quaternion_rotate

CONTROL_DT = 0.02


def _bilateral(*axes: str) -> tuple[str, ...]:
    return tuple(f"{axis}_{side}_joint" for side in ("l", "r") for axis in axes)


LEG_JOINTS = _bilateral("hip_roll", "hip_pitch", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
SWING_JOINTS = _bilateral("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch")
# Serial joint coordinates in the Lite XML and the native velocity binding.
LITE_JOINTS = LEG_JOINTS + SWING_JOINTS
PRO_HAND_JOINTS = {
    side: tuple(f"{side}_{finger}_{i}_joint"
                for finger in ("thumb", "index", "middle", "ring", "little")
                for i in range(1, 5 if finger == "thumb" else 3))
    for side in ("left", "right")
}
PRO_BODY_JOINTS = (LITE_JOINTS + _bilateral("elbow_yaw", "wrist_pitch", "wrist_roll")
                   + ("body_yaw_joint", "head_yaw_joint", "head_pitch_joint", "head_roll_joint"))
PRO_JOINTS = PRO_BODY_JOINTS + PRO_HAND_JOINTS["left"] + PRO_HAND_JOINTS["right"]


class VelocityBackend(Protocol):
    """Matches tienkung_velocity.VelocityController. The backend owns its history."""

    def reset(self) -> None: ...

    def step(self, q: np.ndarray, dq: np.ndarray, gravity: np.ndarray, gyro: np.ndarray,
             cmd: np.ndarray) -> np.ndarray:
        """Return 20 absolute positions in LITE_JOINTS order, in radians."""
        ...


def _vector(value, size: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must be a finite vector of length {size}")
    return result


def _check_names(actual, expected, label: str) -> None:
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    if missing or extra:
        raise ValueError(f"{label}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def _positions(targets: Mapping[str, float]) -> dict[str, float]:
    values = _vector(list(targets.values()), len(targets), "position targets")
    return dict(zip(targets, values.tolist(), strict=True))


@dataclass(frozen=True)
class WalkTargets:
    legs: Mapping[str, float]
    swing: Mapping[str, float]
    is_pro: bool

    def compose(self, *, upper_body: Mapping[str, float] | None = None,
                hands: Mapping[str, Mapping[str, float]] | None = None) -> ControlCommand:
        """Use swing suggestions unless explicitly replaced. Supply every other joint."""
        upper_body = {} if upper_body is None else upper_body
        hands = {} if hands is None else hands
        if set(upper_body).intersection(LEG_JOINTS):
            raise ValueError("upper body cannot override leg targets")
        _check_names(self.legs, LEG_JOINTS, "legs")
        _check_names(self.swing, SWING_JOINTS, "swing")
        body = {**self.legs, **self.swing, **upper_body}
        _check_names(body, PRO_BODY_JOINTS if self.is_pro else LITE_JOINTS, "body targets")
        _check_names(hands, PRO_HAND_JOINTS if self.is_pro else (), "hand sides")
        for side, joints in hands.items():
            _check_names(joints, PRO_HAND_JOINTS[side], f"{side} hand targets")
        return ControlCommand(_positions(body), {s: _positions(h) for s, h in hands.items()}, {})


class TienKungController:
    """One backend instance per robot. Reset at episode boundaries only."""

    def __init__(self, backend: VelocityBackend):
        self.backend = backend
        self.reset()

    def reset(self) -> None:
        self.backend.reset()
        self._last_time = None

    def step(self, state: RobotStateSample, velocity: Sequence[float]) -> WalkTargets:
        """Consume one measured sample and body-frame (vx, vy, yaw rate) in m/s, rad/s."""
        if state.fell:
            raise ValueError("cannot walk from a fallen state")
        now = state.sim_time_s
        if not np.isscalar(now) or not np.isfinite(now) or now < 0:
            raise ValueError("invalid simulation time")
        if self._last_time is not None and abs(now - self._last_time - CONTROL_DT) > 1e-6:
            raise ValueError("expected one sample every 20 ms, reset at episode boundaries")

        names = state.joint_names
        if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
            raise ValueError("joint names must be nonempty and unique")
        is_pro = "body_yaw_joint" in names
        _check_names(names, PRO_JOINTS if is_pro else LITE_JOINTS, "measured joints")
        index = {name: i for i, name in enumerate(names)}
        order = [index[n] for n in LITE_JOINTS]
        q = _vector(state.joint_position, len(names), "joint positions")[order]
        dq = _vector(state.joint_velocity, len(names), "joint velocities")[order]
        _vector(state.root_position_w, 3, "root position")
        quat = _vector(state.root_quaternion_wxyz, 4, "root quaternion")
        gravity = quaternion_rotate(quaternion_conjugate(quat), [0., 0., -1.])
        gyro = _vector(state.root_angular_velocity_body, 3, "body gyro")
        cmd = _vector(velocity, 3, "velocity command")
        targets = _vector(self.backend.step(q, dq, gravity, gyro, cmd), 20, "backend targets")
        self._last_time = now
        values = targets.tolist()
        legs = dict(zip(LEG_JOINTS, values[:12], strict=True))
        if is_pro:
            # The native Lite controller rounds the +30 degree ankle stop to
            # .5236 rad. Only reconcile that rounding at the Walker boundary.
            for name in ('ankle_pitch_l_joint', 'ankle_pitch_r_joint'):
                if np.pi / 6 < legs[name] <= .5236:
                    legs[name] = np.pi / 6
        return WalkTargets(legs, dict(zip(SWING_JOINTS, values[12:], strict=True)), is_pro)
