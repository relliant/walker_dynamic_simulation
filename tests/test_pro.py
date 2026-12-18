"""Real free-root dynamics and named Pro actuator tests (no ROS or hardware)."""
import unittest
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.tienkung import LITE_JOINTS, PRO_BODY_JOINTS, PRO_JOINTS, TienKungController
from atlas_harness.adapters.tienkung.pro import ProSimulation
from atlas_harness.app.walker import PRO_URDF

from atlas_harness.app.walker import WALKER_MODEL as MODEL


@unittest.skipUnless(PRO_URDF.is_file(), 'requires original Pro URDF and meshes')
class ProTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = ProSimulation(PRO_URDF)
        cls.pro = cls.sim.pro

    def setUp(self):
        self.ex = SimExecution(self.sim)
        self.state = self.ex.begin_episode()

    def test_urdf_inertias_and_joint_axes(self):
        m, d = self.sim.model, self.sim.data
        self.assertEqual((m.nq, m.nv, m.nu, m.neq), (61, 60, 42, 12))
        self.assertEqual(self.state.joint_names, PRO_JOINTS)
        self.assertEqual(len(self.state.body_pose_w), 63)
        self.assertEqual(m.joint('root').type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertAlmostEqual(m.body_mass.sum(), 69.043296)
        robot = ET.parse(PRO_URDF)
        for link in robot.findall('link'):
            name = link.get('name')
            body = m.body(name)
            self.assertAlmostEqual(body.mass[0], float(link.find('inertial/mass').get('value')))
            origin = link.find('inertial/origin')
            np.testing.assert_allclose(body.ipos, np.fromstring(origin.get('xyz'), sep=' '), atol=1e-9)
            # Compare in link coordinates. Principal axes can be permuted or reversed.
            rotation = d.body(name).xmat.reshape(3, 3).T @ d.body(name).ximat.reshape(3, 3)
            tensor = rotation @ np.diag(body.inertia) @ rotation.T
            inertia = link.find('inertial/inertia')
            expected = [[float(inertia.get('i' + ''.join(sorted((x, y))))) for x in 'xyz'] for y in 'xyz']
            np.testing.assert_allclose(tensor, expected, atol=1e-7, err_msg=name)
        for joint in robot.findall("joint[@type='revolute']"):
            axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            np.testing.assert_allclose(m.joint(joint.get('name')).axis, axis / np.linalg.norm(axis), atol=1e-7)

    def test_hand_limits_and_atomic_rejection(self):
        for side, names in self.pro.active_hands.items():
            self.assertEqual(len(names), 6)
            inputs = dict.fromkeys(names, .2)
            expanded = self.pro.hand_targets(side, inputs)
            self.assertEqual(len(expanded), 12)
            self.assertAlmostEqual(expanded[f'{side}_thumb_4_joint'], .2 * 1.1425 * .7508)
            self.assertAlmostEqual(expanded[f'{side}_index_2_joint'], .2 * 1.1169)
            # Legal thumb_2 angle but impossible thumb_3 angle.
            inputs[f'{side}_thumb_2_joint'] = .4
            with self.assertRaisesRegex(ValueError, 'thumb_3'):
                self.pro.hand_targets(side, inputs)
        for name, value in [('left_thumb_3_joint', .1), ('head_yaw_joint', 2.), ('body_yaw_joint', np.nan),
                            ('ankle_pitch_l_joint', .5236), ('ankle_pitch_r_joint', .524)]:
            targets = dict.fromkeys(PRO_JOINTS, 0.)
            targets[name] = value
            with self.assertRaises(ValueError):
                self.sim.control_tick(targets)
            self.assertEqual(self.sim.data.time, 0.)
            np.testing.assert_array_equal(self.sim.data.ctrl, 0.)

    @unittest.skipUnless(MODEL.is_file(), 'requires native ONNX deployment')
    def test_standing_takeover_and_release(self):
        from tienkung_velocity import VelocityController
        controller = TienKungController(VelocityController(str(MODEL)))
        state = self.state
        upper = {n: 0. for n in PRO_BODY_JOINTS if n not in LITE_JOINTS}
        for k in range(500):
            walk = controller.step(state, (0., 0., 0.))
            if k == 100:
                hold = dict(walk.swing)
                start = state.root_position_w.copy()
            amount = max(0., min(1., (k-100)/100, (400-k)/100))
            if 100 <= k < 400:
                upper.update(hold)
                upper.update(head_yaw_joint=.12*amount, body_yaw_joint=.1*amount,
                             wrist_pitch_l_joint=.15*amount, elbow_yaw_r_joint=-.1*amount,
                             elbow_pitch_l_joint=hold['elbow_pitch_l_joint']-.22*amount,
                             elbow_pitch_r_joint=hold['elbow_pitch_r_joint']-.22*amount)
            if k == 400:
                upper = {n: 0. for n in PRO_BODY_JOINTS if n not in LITE_JOINTS}
            hands = {}
            for side, names in self.pro.active_hands.items():
                values = np.array([.4, .2, .5, .5, .5, .5]) * amount * (1 if side == 'left' else .8)
                hands[side] = self.pro.hand_targets(side, dict(zip(names, values, strict=True)))
            self.ex.send_command(walk.compose(upper_body=upper, hands=hands))
            state = self.ex.read_state()
            self.assertFalse(state.fell)
            if k in (299, 499):
                measured = dict(zip(state.joint_names, state.joint_position, strict=True))
                self.assertLess(np.linalg.norm(state.root_position_w - start), .01)
                self.assertEqual(controller.backend.mode, 'standing')
                # Position servos need a static deflection to support the arms.
                # Check the equilibrium against the actual gravity load at rest.
                for name, target in upper.items():
                    joint = self.sim.model.joint(name)
                    kp = self.sim.model.actuator(name).gainprm[0]
                    load = self.sim.data.qfrc_bias[joint.dofadr[0]]
                    self.assertAlmostEqual(measured[name], target - load / kp, delta=.005, msg=name)
                for name, target in {**hands['left'], **hands['right']}.items():
                    self.assertAlmostEqual(measured[name], target, delta=.01, msg=name)
                for child, (parent, scale, offset) in self.pro.mimic.items():
                    self.assertAlmostEqual(measured[child], measured[parent]*scale + offset, delta=.001)
        self.assertAlmostEqual(state.sim_time_s, 10.)


if __name__ == '__main__':
    unittest.main()
