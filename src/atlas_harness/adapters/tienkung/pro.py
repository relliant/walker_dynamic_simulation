"""Free-root TienKung Pro, built in memory from the original two-hand URDF."""
from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from atlas_harness.adapters.mujoco.camera import NativeMuJoCoCameraRenderer
from atlas_harness.adapters.mujoco.rendering import MuJoCoRenderOptions
from .controller import CONTROL_DT, PRO_JOINTS
from .description import ProDescription
from .drives import pro_gains
from .simulation import TienKungSimulation


def _load_waist(spec: mj.MjSpec) -> None:
    # The original binary STL has 299,904 faces. MuJoCo's STL decoder caps
    # this at 200,000. Feed the exact indexed triangles to the mesh compiler.
    mesh = spec.mesh('waist_yaw_link')
    path = Path(spec.meshdir) / mesh.file
    with path.open('rb') as stream:
        header = stream.read(84)
        count = int.from_bytes(header[80:], 'little')
        if not count or path.stat().st_size != 84 + 50 * count:
            raise ValueError(f'expected binary STL: {path}')
        faces = np.fromfile(stream, dtype='(3,)<f4,(3,3)<f4,<u2', count=count)
    vertices, indices = np.unique(faces['f1'].reshape(-1, 3), axis=0, return_inverse=True)
    mesh.file = ''
    mesh.uservert = vertices.ravel()
    mesh.userface = indices.ravel()


def _contacts(spec: mj.MjSpec) -> None:
    # Bit 2 hits the Scene13 floor, structures and articulated fixtures. Exclude
    # robot-robot pairs, as in the Pro Isaac profile, including adjacent fingers.
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity, geom.group = 2, 1 | 4 | 8, 4
    for side in ('l', 'r'):
        foot = spec.body(f'ankle_roll_{side}_link')
        collision, = [g for g in foot.geoms if g.contype]
        spec.delete(collision)
        # Same ankle axes, height and -57 mm sole as the training model. Keep
        # the Pro visual mesh and the URDF's explicit foot mass and inertia.
        for i, y in enumerate((.025, -.025)):
            foot.add_geom(name=f'sole_{side}_{i}', type=mj.mjtGeom.mjGEOM_CYLINDER,
                          size=[.015, .115, 0.], pos=[.035, y, -.042], quat=[.707105, 0., .707108, 0.],
                          contype=2, conaffinity=1 | 4 | 8, group=4)


class ProModel(ProDescription):
    """Compile the URDF with MuJoCo sensors, drives and contact geometry."""

    def make_spec(self) -> mj.MjSpec:
        robot = self.resolved_robot()
        ET.SubElement(ET.SubElement(robot, 'mujoco'), 'compiler', fusestatic='false', discardvisual='false',
                      strippath='true', meshdir=str(self.urdf.parents[1] / 'meshes') + '/')
        spec = mj.MjSpec.from_string(ET.tostring(robot, encoding='unicode'))
        _load_waist(spec)
        _contacts(spec)
        pelvis = spec.body('pelvis')
        pelvis.pos[2] = 1.
        pelvis.add_freejoint(name='root')
        pelvis.add_site(name='root_imu', size=[.001, 0., 0.], group=4)
        for name, kind in (('position', mj.mjtSensor.mjSENS_FRAMEPOS),
                           ('orientation', mj.mjtSensor.mjSENS_FRAMEQUAT),
                           ('angular-velocity', mj.mjtSensor.mjSENS_GYRO)):
            spec.add_sensor(name=name, type=kind, objtype=mj.mjtObj.mjOBJ_SITE, objname='root_imu')
        # The fixed URDF link is already a ROS optical frame. Both channels use
        # the RGB focal length and aperture with square pixels at 640 x 480.
        fovy = math.degrees(2 * math.atan(.75 * 44.76 / (2 * 24.)))
        spec.body('ob_camera_head_link').add_camera(name='robot_rgbd', quat=[0., 1., 0., 0.], fovy=fovy)
        for name in PRO_JOINTS:
            for kind in (mj.mjtSensor.mjSENS_JOINTPOS, mj.mjtSensor.mjSENS_JOINTVEL):
                spec.add_sensor(type=kind, objtype=mj.mjtObj.mjOBJ_JOINT, objname=name)
            if name.startswith(('left_', 'right_')):
                # Reflected inertia regularizes tiny distal links in the 1 ms solver.
                spec.joint(name).armature = 1e-4
            if name not in self.mimic:
                drive = spec.add_actuator(name=name, trntype=mj.mjtTrn.mjTRN_JOINT, target=name)
                kp, kd = pro_gains(name)
                drive.set_to_position(kp, kv=kd)
        # MuJoCo 3.13 imports the URDF mimic tags as joint equalities.
        for eq in spec.equalities:
            eq.solref = [.005, 1.]
            eq.solimp[:2] = [.97, .99]
        return spec

    def check_model(self, model: mj.MjModel) -> None:
        if not math.isclose(model.body('pelvis').subtreemass[0], 69.043296, abs_tol=1e-6):
            raise ValueError('incorrect Pro mass, verify the original two-hand URDF and inertias')
        for name, (lo, hi, effort) in self.limits.items():
            j = model.joint(name)
            if (not j.limited[0] or not np.allclose(j.range, [lo, hi]) or not model.jnt_actfrclimited[j.id]
                    or not np.allclose(model.jnt_actfrcrange[j.id], [-effort, effort])):
                raise ValueError(f'missing Pro joint or torque limit: {name}')
        coupled = {}
        for i in np.flatnonzero(model.eq_type == mj.mjtEq.mjEQ_JOINT):
            child = model.joint(model.eq_obj1id[i]).name
            if child in self.mimic:
                parent = model.joint(model.eq_obj2id[i]).name
                offset, scale = model.eq_data[i, :2]
                coupled[child] = (parent, scale, offset)
        if coupled != self.mimic:
            raise ValueError('Pro hand coupling did not survive compilation, use MuJoCo 3.13.0')


class ProSimulation(TienKungSimulation):
    """Flat ground with optional solid boxes (centre x, y, full width x, y, height)."""

    render_options = MuJoCoRenderOptions(geom_groups=(1, 1, 1, 0, 0, 0))

    def __init__(self, urdf: str | Path, *, obstacles=()):
        pro = ProModel(urdf)
        spec = pro.make_spec()
        self._camera = None
        spec.worldbody.add_geom(name='floor', type=mj.mjtGeom.mjGEOM_PLANE, size=[0., 0., .01],
                                contype=8, conaffinity=15, friction=[.9, .9, .001], solref=[.025, 1.])
        for i, box in enumerate(obstacles):
            values = np.asarray(box, dtype=float)
            if values.shape != (5,) or not np.isfinite(values).all() or min(values[2:]) <= 0:
                raise ValueError('expected finite obstacle x, y, x size, y size, height with positive sizes')
            x, y, dx, dy, height = values
            spec.worldbody.add_geom(name=f'obstacle_{i}', type=mj.mjtGeom.mjGEOM_BOX,
                                    pos=[x, y, height/2], size=[dx/2, dy/2, height/2],
                                    contype=8, conaffinity=15, rgba=[.88, .36, .12, 1.])
        spec.option.timestep = CONTROL_DT / 20
        spec.option.gravity[2] = -9.8
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
        spec.option.jacobian = mj.mjtJacobian.mjJAC_SPARSE
        spec.option.noslip_iterations = 4
        spec.option.impratio = 10.
        self._bind_model(spec.compile(), substeps=20, pro=pro)

    def capture(self):
        if self._camera is None:
            self._camera = NativeMuJoCoCameraRenderer(self.model, render_options=self.render_options)
        return self._camera.capture(self.model, self.data, frame_id=round(self.data.time / CONTROL_DT),
                                    sim_time_s=self.data.time)

    def close(self):
        if self._camera is not None:
            self._camera.close()
            self._camera = None
