"""Adapt the existing simulator's unique stepping API to ExecutionPort."""
from __future__ import annotations

import numpy as np

from atlas_harness.core.execution import CapturePacket
from atlas_harness.core.grounding import RgbdFrame


class SimExecution:
    deferred_feedback = False

    def __init__(self, simulator):
        self.simulator = simulator
        self._observation = None

    def begin_episode(self):
        self._observation = self.simulator.reset_episode()
        return self._observation

    def read_state(self):
        if self._observation is None:
            raise RuntimeError("begin_episode must precede read_state")
        return self._observation

    def send_command(self, command):
        targets = dict(command.body_targets)
        for hand in command.hand_joint_targets.values():
            if set(targets) & set(hand):
                raise ValueError("body and hand joint targets overlap")
            targets.update(hand)
        self._observation = self.simulator.control_tick(targets)

    def latest_capture(self, *, episode_id, spec_version):
        observation = self.read_state()
        image = getattr(observation, 'rgbd', None)
        if image is None:
            image = self.simulator.capture()  # On-demand RGB-D at the same physics tick.
        if abs(observation.sim_time_s - image.sim_time_s) > 1e-9:
            raise ValueError("camera and measured robot state must share capture time")
        frame = RgbdFrame(image.frame_id, episode_id, spec_version, image.sim_time_s,
                          np.array(image.rgb, copy=True), np.array(image.distance_to_image_plane, copy=True),
                          np.array(image.intrinsic_matrix, copy=True), np.array(image.camera_position_w, copy=True),
                          np.array(image.camera_quaternion_ros_wxyz, copy=True))
        return CapturePacket(frame, observation)

    def joint_limits(self, names):
        return self.simulator.reference_joint_position_limits(names)

    def close(self):
        close = getattr(self.simulator, "close", None)
        if close is not None:
            close()
