"""Closed-loop Walker steering from on-board depth and measured pelvis pose."""
import math

import numpy as np

from atlas_harness.core.floor_map import FloorMap
from atlas_harness.core.geometry import quaternion_rotate
from .navigation import pose, wrap


def _body_samples(poses):
    """Cover the long gaps between joint origins without masking a disk around the robot."""
    samples = [xyz for xyz, _ in poses.values()]
    waist, quat = poses['waist_yaw_link']
    samples.extend(waist + quaternion_rotate(quat, np.array([[.04, 0., .17], [.04, 0., .34]])))
    for side in 'lr':
        hip = poses[f'hip_yaw_{side}_link'][0]
        knee = poses[f'knee_pitch_{side}_link'][0]
        ankle, quat = poses[f'ankle_roll_{side}_link']
        samples.extend(((hip + knee) / 2, (knee + ankle) / 2,
                        ankle + quaternion_rotate(quat, np.array([.10, 0., 0.]))))
    return np.asarray(samples)


class DepthRoute:
    """A single navigation request. No simulator handle, objects or waypoints supplied by the scene."""
    pitch = .36
    update_ticks = 15

    def __init__(self, state, goal):
        self.goal = goal
        # Both feet are planted on entry. The sole is 57 mm below its ankle.
        floor_z = min(state.body_pose_w[f'ankle_roll_{s}_link'][0][2] for s in 'lr') - .057
        self.grid = FloorMap(state.root_position_w[:2], floor_z)
        self.frames = self.plans = 0
        self.reason = None
        self.docking = False
        self.detour = False
        self.waypoint = None
        self.direct = False

    def _observe(self, walker):
        try:
            frame = walker.look()
        except (RuntimeError, ValueError):
            # A missing or unsynchronized frame during travel must lead to
            # active braking before returning control to the caller.
            return False
        self.frames += 1
        state = walker.state()
        return self.grid.integrate(frame, state.root_position_w[:2], _body_samples(state.body_pose_w))

    def scan(self, walker):
        # Look down first, then scan both sides if the direct route is unclear.
        for angle in (None, 0., 1.05, -1.05, 0.):
            if angle is not None:
                walker.posture(head=(angle, self.pitch, 0.))
            if not self._observe(walker):
                self.reason = 'missing_depth'
                return
            if angle == 0.:
                self.waypoint = None
                self._plan(walker.state())
                # Never sweep the arms around a stance already too close to
                # furniture. Recheck after seeing both sides as well.
                if self.direct or self.reason in ('goal_blocked', 'insufficient_clearance'):
                    return
        x, y, yaw = pose(walker.state())
        bearing = wrap(math.atan2(self.goal[1] - y, self.goal[0] - x) - yaw)
        if abs(bearing) > 2.:
            waist = math.copysign(min(2.5, abs(bearing)), bearing)
            walker.posture(waist=waist, head=(bearing - waist, self.pitch, 0.))
            observed = self._observe(walker)
            walker.posture(waist=0., head=(0., self.pitch, 0.))
            if not observed:
                self.reason = 'missing_depth'
                return
            self.waypoint = None
            self._plan(walker.state())

    def _plan(self, state):
        xy = state.root_position_w[:2]
        self.waypoint, self.direct, self.reason = self.grid.route(xy, self.goal[:2], self.waypoint)
        self.plans += 1
        if self.reason is None and not self.direct:
            dx, dy = self.goal[:2] - xy
            wx, wy = self.waypoint - xy
            self.detour |= abs(dx*wy - dy*wx) > .12 * math.hypot(dx, dy)
        self.docking = self.direct and np.linalg.norm(xy - self.goal[:2]) < .90

    def update(self, walker, tick):
        if tick % self.update_ticks == 0:
            if not self._observe(walker):
                self.reason = 'missing_depth'
            else:
                self._plan(walker.state())

    def steer(self, state, feedback, speed):
        x, y, yaw = pose(state)
        dx, dy = self.waypoint - (x, y)
        bearing = wrap(math.atan2(dy, dx) - yaw)
        # Slow before tight bends. Use lateral motion for the part of the
        # turn the heading controller cannot yet follow.
        forward = speed * np.clip(1.2 - 1.15 * abs(bearing), 0., 1.)
        command = feedback.command(forward, .085 * math.sin(bearing), bearing)
        if feedback.gait_tick < 25 and abs(bearing) < .25:
            # Start above the native 0.05 threshold through the first weight
            # shift. Applying steady-state drift compensation too early at low
            # speed can take a backward step into the camera's blind spot.
            command[0] = max(.06, command[0])
        return command

    def report(self):
        return dict(depth_frames=self.frames, plans=self.plans, detour=bool(self.detour), reason=self.reason)
