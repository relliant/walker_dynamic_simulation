"""Check planned and measured arm motion against Walker's own URDF collision meshes."""
import mujoco as mj
import numpy as np

from ..tienkung.kinematics import ARMS
from ..tienkung.pro import ProModel


class ArmClearance:
    minimum = .005
    braking = .032

    def __init__(self, pro):
        # This independent FK model has no environment, handles or object state.
        model = self.model = ProModel(pro.urdf).make_spec().compile()
        self.data = mj.MjData(model)
        self.index = {name: model.joint(name).qposadr[0] for name in pro.limits}
        # Follow the elbow subtrees, including fixed palm mounts whose names
        # do not have the finger prefix. Adjacent links share joint surfaces.
        groups = {'left': [], 'right': [], 'body': []}
        elbows = {model.joint(arm[3]).bodyid[0]: side for side, arm in ARMS.items()}
        for i in np.flatnonzero(model.geom_contype):
            body = model.geom_bodyid[i]
            if model.body(body).name.startswith('shoulder'):
                continue
            while body and body not in elbows:
                body = model.body_parentid[body]
            groups[elbows.get(body, 'body')].append(i)
        self.pairs = [(groups['left'], groups['right']),
                      (groups['left'] + groups['right'], groups['body'])]

    def _nearby(self, margin):
        m, d = self.model, self.data
        mj.mj_fwdPosition(m, d)
        for a, b in self.pairs:
            dist = np.linalg.norm(d.geom_xpos[a, None] - d.geom_xpos[b], axis=2)
            for i, j in np.argwhere(dist < m.geom_rbound[a, None] + m.geom_rbound[b] + margin):
                gap = mj.mj_geomDistance(m, d, a[i], b[j], margin, None)
                if gap < margin:
                    yield (a[i], b[j]), gap

    def measured(self, state, margin=braking):
        """Actual arm gaps inside the braking margin, keyed by geometry pair."""
        self.data.qpos[[self.index[n] for n in state.joint_names]] = state.joint_position
        return dict(self._nearby(margin))

    def links(self, pair):
        return [self.model.body(self.model.geom_bodyid[g]).name for g in pair]

    def begin_motion(self, state):
        self.peak = self.measured(state)
        self.warning = None

    def observe(self, state):
        gaps = self.measured(state)
        for pair, gap in gaps.items():
            if gap < self.minimum:
                raise RuntimeError(f'Walker arm clearance below 5 mm at {self.links(pair)}')
            # Brake on entry. A subsequent retreat can start inside the band.
            # Compare each pair to its best gap, so small inward steps add up.
            if self.warning is None and (pair not in self.peak or gap < self.peak[pair] - .001):
                self.warning = dict(links=self.links(pair), gap_mm=round(gap * 1000, 2))
        self.peak = {pair: max(gap, self.peak.get(pair, gap)) for pair, gap in gaps.items()}

    def check(self, state, paths, linear):
        """Return the first close link pair. This is not a certificate of obstacle clearance."""
        d = self.data
        self.preview_warning = None
        closest = self.braking
        d.qpos[[self.index[n] for n in state.joint_names]] = state.joint_position
        ids = [self.index[n] for n in linear]
        initial = d.qpos[ids].copy()
        delta = np.array(list(linear.values())) - initial
        curves = [([self.index[n] for n in ARMS[side]], path.curve) for side, path in paths.items()]
        # Sample the geometric curves, independent of the time-scaling used by the servo.
        steps = max([20, *(int(np.ceil(path.seconds * 15)) for path in paths.values())])
        for u in np.linspace(0., 1., steps + 1):
            d.qpos[ids] = initial + u * delta
            for indices, curve in curves:
                d.qpos[indices] = curve(u)
            for pair, gap in self._nearby(closest):
                if gap < self.minimum:
                    return self.links(pair)
                if gap < closest:
                    closest = gap
                    self.preview_warning = dict(links=self.links(pair), gap_mm=round(gap * 1000, 2))
        return None
