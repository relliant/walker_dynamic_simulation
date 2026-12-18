"""Simulation feedback with a synchronous RGB-D observation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .camera import RgbdSnapshot


@dataclass(frozen=True)
class RobotObservation:
    sim_time_s: float
    joint_names: tuple[str, ...]
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    root_position_w: np.ndarray
    root_quaternion_wxyz: np.ndarray
    root_angular_velocity_body: np.ndarray
    body_pose_w: Mapping[str, tuple[np.ndarray, np.ndarray]]
    rgbd: RgbdSnapshot
    fell: bool
    root_linear_velocity_w: np.ndarray | None = None
    body_velocity_w: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None
