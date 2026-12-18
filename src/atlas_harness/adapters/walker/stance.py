"""Short, translation-only stance corrections on observed level ground in simulation."""
import numpy as np
from scipy.spatial import cKDTree

from atlas_harness.core.floor_map import FloorMap
from atlas_harness.core.geometry import quaternion_rotate
from atlas_harness.core.grounding import backproject
from .navigation import pose, rotation, wrap
from .routing import _body_samples


class StanceGuard:
    """A guard for the existing docking controller. No seeded floor or scene access."""
    docking = True
    max_shift = .34
    # Horizontal half-envelope including the relaxed arms and a margin for sway.
    envelope = np.array([.25, .46])

    def __init__(self, start, goal):
        self.start = pose(start)
        self.axes = rotation(self.start[2])
        self.shift = (goal[:2] - self.start[:2]) @ self.axes
        ankles = np.array([start.body_pose_w[f'ankle_roll_{s}_link'][0] for s in 'lr'])
        self.z = ankles[:, 2].min() - .057
        self.feet = (ankles[:, :2] - self.start[:2]) @ self.axes + [.035, 0.]
        self.reason = None
        self.frames = 0
        self.options = []

    def _observe(self, walker):
        try:
            frame = walker.look()
        except (ValueError, RuntimeError):
            self.reason = 'missing_depth'
            return None
        self.frames += 1
        mask = np.zeros_like(frame.depth, dtype=bool)
        mask[::3, ::3] = True
        pts = backproject(frame, mask, max_depth=3.)
        xy = (pts[:, :2] - self.start[:2]) @ self.axes
        height = pts[:, 2] - self.z
        ground = np.abs(height) < .04
        # Level-ground only. A visible drop is also a reason to stop.
        solid = (np.abs(height) > .055) & (height < 1.95) & (np.linalg.norm(xy, axis=1) < 1.2)
        if solid.any():
            solid[solid] = cKDTree(_body_samples(walker.state().body_pose_w)).query(pts[solid])[0] > .15
        if not ground.any() and not solid.any():
            self.reason = 'missing_depth'
            return None
        return xy[ground], xy[solid]

    def _support(self, floor):
        # The only proprioceptive support is the two planted soles. Never mark
        # the whole camera blind spot as floor. Retain separate visual evidence.
        # Two 15 mm radius sole cylinders are centred at y=±25 mm.
        x, y = np.meshgrid(np.linspace(-.115, .115, 25), [-.04, -.025, .025, .04])
        planted = (self.feet[:, None] + np.c_[x.ravel(), y.ravel()]).reshape(-1, 2)
        self.ground = cKDTree(floor)
        self.support = cKDTree(np.vstack([floor, planted]))

    def _check(self, shift, obstacles):
        length = np.linalg.norm(shift)
        if not .04 <= length <= self.max_shift + 1e-9:
            return 'invalid_shift'
        # Account for the pre-brake reference behind the intended stop and
        # the forward part of the final stride. Reject any swept obstruction.
        if self._blocked(np.zeros(2), shift, obstacles):
            return 'swept_obstacle'
        if len(obstacles):
            before = np.linalg.norm(obstacles, axis=1).min()
            if before < FloorMap.clearance and np.linalg.norm(obstacles-shift, axis=1).min() <= before + .02:
                return 'must_move_away'
        # On level ground sample both sole centres through the shift. Require
        # support within half a sole length, and actual depth at the leading
        # landing and beyond it, not just an overlap with the starting stance.
        path = self.feet[:, None] + np.linspace([0., 0.], shift, 18)
        if self.support.query(path)[0].max() > .115:
            return 'unobserved_support'
        leading = self.feet[np.argmax(self.feet @ shift)] + shift
        if self.ground.query([leading, leading + .10 * shift / length])[0].max() > .045:
            return 'unobserved_landing'
        return None

    def _blocked(self, current, target, obstacles):
        low = np.minimum(current, target - [.10, .025]) - self.envelope
        high = np.maximum(current, target) + self.envelope
        return bool(((obstacles >= low) & (obstacles <= high)).all(axis=1).any())

    def scan(self, walker):
        # Roll the camera out past each shoulder; never twist the waist near furniture.
        observed = []
        for direction in ((1.57, .435, -.45), (-1.57, .435, .45), (0., .36, 0.)):
            walker.posture(head=direction)
            cloud = self._observe(walker)
            if cloud is None:
                return
            observed.append(cloud)
        floor, solid = (np.vstack(group) for group in zip(*observed))
        self._support(floor)
        self.reason = self._check(self.shift, solid)
        if self.reason:
            # Geometry only: no ranking, no automatic substitute for the requested step.
            for x in range(-30, 31, 5):
                for y in range(-30, 31, 5):
                    trial = np.array([x, y]) / 100
                    if self._check(trial, solid) is None:
                        self.options.append(trial.tolist())

    def _supported(self, state):
        # The pre-brake stride can extend beyond the nominal target. Check the
        # measured sole footprint, ignoring a foot while it is swinging high.
        for side in 'lr':
            ankle, quat = state.body_pose_w[f'ankle_roll_{side}_link']
            sole = ankle + quaternion_rotate(quat, np.array([[-.08, 0., -.057], [.035, 0., -.057],
                                                           [.15, 0., -.057]]))
            if sole[:, 2].min() > self.z + .04:
                continue
            xy = (sole[:, :2] - self.start[:2]) @ self.axes
            if self.support.query(xy)[0].min() > .115:
                return False
        return True

    def update(self, walker, tick):
        if tick % 15:
            return
        state = walker.state()
        now = pose(state)
        current = (now[:2] - self.start[:2]) @ self.axes
        cloud = self._observe(walker)
        if cloud is None:
            return
        if (abs(wrap(now[2]-self.start[2])) > .16 or
                np.any(current < np.minimum(0., self.shift) - [.16, .12]) or
                np.any(current > np.maximum(0., self.shift) + .12)):
            self.reason = 'outside_survey'
        elif self._blocked(current, self.shift, cloud[1]):
            self.reason = 'swept_obstacle'
        elif not self._supported(state):
            self.reason = 'unobserved_support'

    def report(self):
        return dict(reason=self.reason, depth_frames=self.frames, alternatives=self.options)
