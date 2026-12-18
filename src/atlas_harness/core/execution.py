"""Backend-neutral robot execution data.

Times are in the backend's common observation clock. A capture's state is the
state associated with its image, rather than the latest control-loop state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .grounding import RgbdFrame


@dataclass(frozen=True)
class RobotStateSample:
    sim_time_s: float
    joint_names: tuple[str, ...]
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    root_position_w: np.ndarray
    root_quaternion_wxyz: np.ndarray
    root_angular_velocity_body: np.ndarray
    body_pose_w: Mapping[str, tuple[np.ndarray, np.ndarray]]
    fell: bool
    root_linear_velocity_w: np.ndarray | None = None
    body_velocity_w: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None


@dataclass(frozen=True)
class ControlCommand:
    body_targets: Mapping[str, float]
    hand_joint_targets: Mapping[str, Mapping[str, float]]
    hand_normalized: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class CapturePacket:
    frame: RgbdFrame
    state: RobotStateSample
