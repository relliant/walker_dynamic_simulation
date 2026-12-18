"""Offline controller tests. No external robot assets, binding or simulator needed."""
from dataclasses import replace
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.tienkung import (
    LEG_JOINTS, LITE_JOINTS, PRO_BODY_JOINTS, PRO_HAND_JOINTS, PRO_JOINTS, SWING_JOINTS,
    TienKungController,
)
from atlas_harness.core.execution import RobotStateSample

ZERO = (0., 0., 0.)


def sample(names=LITE_JOINTS, time=0.):
    i = np.arange(len(names), dtype=float)
    return RobotStateSample(time, names, i / 100, 1 - i / 10, np.array([0., 0., 1.]),
                            np.array([2., 2., 0., 0.]), np.array([.1, -.2, .3]), {}, False)


class NativeStub:
    def reset(self):
        self.calls = []

    def step(self, q, dq, gravity, gyro, cmd):
        self.calls.append((q, dq, gravity, gyro, cmd))
        return np.arange(20) / 50 - .2


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.native = NativeStub()
        self.controller = TienKungController(self.native)

    def test_import_needs_neither_torch_nor_simulation(self):
        subprocess.run([sys.executable, "-I", "-c", "import sys, atlas_harness.adapters.tienkung, atlas_harness.adapters.walker\n"
                        "assert not {'torch', 'mujoco', 'isaaclab', 'tienkung_velocity'} & sys.modules.keys()"],
                       check=True)

    def test_only_walker_backend_ankle_rounding_is_reconciled(self):
        for names, requested, expected in [(LITE_JOINTS, .5236, .5236), (PRO_JOINTS, .5236, np.pi / 6),
                                           (PRO_JOINTS, .524, .524), (PRO_JOINTS, .52, .52)]:
            self.controller.reset()
            with patch.object(self.native, 'step', return_value=np.full(20, requested)):
                walk = self.controller.step(sample(names), ZERO)
            for name, value in {**walk.legs, **walk.swing}.items():
                self.assertEqual(value, expected if name.startswith('ankle_pitch_') else requested)

    def test_native_inputs_and_unscaled_output(self):
        state = sample()
        indices = np.random.default_rng(12).permutation(20)
        shuffled = replace(state, joint_names=tuple(LITE_JOINTS[i] for i in indices),
                           joint_position=state.joint_position[indices], joint_velocity=state.joint_velocity[indices])
        walk = self.controller.step(shuffled, ZERO)
        q, dq, gravity, gyro, cmd = self.native.calls[0]
        np.testing.assert_array_equal(q, state.joint_position)
        np.testing.assert_array_equal(dq, state.joint_velocity)
        np.testing.assert_allclose(gravity, [0., -1., 0.], atol=1e-15)
        np.testing.assert_array_equal(gyro, state.root_angular_velocity_body)
        np.testing.assert_array_equal(cmd, ZERO)
        self.assertEqual(tuple(walk.legs), LEG_JOINTS)
        self.assertEqual(tuple(walk.swing), SWING_JOINTS)
        command = walk.compose()
        self.assertEqual(command.body_targets, dict(zip(LITE_JOINTS, np.arange(20) / 50 - .2)))
        self.assertEqual(command.hand_joint_targets, {})
        self.controller.reset()
        self.assertFalse(self.native.calls)

    def test_invalid_feedback_never_reaches_backend(self):
        state = sample()
        for invalid in (dict(fell=True), dict(sim_time_s=np.nan), dict(sim_time_s=-1.),
                        dict(root_position_w=[0, 0, np.nan]), dict(root_quaternion_wxyz=np.zeros(4)),
                        dict(root_quaternion_wxyz=[1, 0, 0, np.inf]), dict(root_angular_velocity_body=[0, 1]),
                        dict(joint_names=LITE_JOINTS[:-1] + LITE_JOINTS[:1]),
                        dict(joint_names=LITE_JOINTS[:-1] + ("unknown",)),
                        dict(joint_velocity=np.full(20, np.nan)), dict(joint_position=np.zeros(19))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.controller.step(replace(state, **invalid), ZERO)
        for cmd in ([0, 0], [0, 0, np.inf], [[0, 0, 0]]):
            with self.assertRaises(ValueError):
                self.controller.step(state, cmd)
        self.assertFalse(self.native.calls)

    def test_time_and_episode_reset(self):
        self.controller.step(sample(time=1.), ZERO)
        for t in (0., 1., 1.01, 1.04):
            with self.assertRaises(ValueError):
                self.controller.step(sample(time=t), ZERO)
        self.controller.step(sample(time=1.02), ZERO)
        self.assertEqual(len(self.native.calls), 2)
        self.controller.reset()
        self.controller.step(sample(), ZERO)
        self.assertEqual(len(self.native.calls), 1)

    def test_bad_absolute_targets(self):
        for result in (np.zeros((1, 20)), np.zeros(19), np.full(20, np.nan)):
            with patch.object(self.native, "step", return_value=result), self.assertRaises(ValueError):
                self.controller.step(sample(), ZERO)

    def test_pro_handover_and_single_send(self):
        simulator = Mock()
        simulator.reset_episode.return_value = sample(PRO_JOINTS[::-1])
        simulator.control_tick.return_value = sample(PRO_JOINTS, .02)
        execution = SimExecution(simulator)
        execution.begin_episode()
        walk = self.controller.step(execution.read_state(), (.3, -.1, .2))
        np.testing.assert_allclose(self.native.calls[0][0], np.arange(53, 33, -1) / 100)
        np.testing.assert_allclose(self.native.calls[0][-1], [.3, -.1, .2])
        upper = {n: -.7 for n in PRO_BODY_JOINTS if n not in LEG_JOINTS}
        hands = {s: dict.fromkeys(joints, .15) for s, joints in PRO_HAND_JOINTS.items()}
        command = walk.compose(upper_body=upper, hands=hands)
        execution.send_command(command)
        simulator.control_tick.assert_called_once_with({**walk.legs, **upper, **hands['left'], **hands['right']})
        self.assertEqual(len(simulator.control_tick.call_args.args[0]), 54)
        self.assertIs(execution.read_state(), simulator.control_tick.return_value)
        self.assertTrue(all(command.body_targets[n] == -.7 for n in SWING_JOINTS))
        self.assertEqual(command.hand_joint_targets, hands)
        held = {n: .1 for n in PRO_BODY_JOINTS if n not in LITE_JOINTS}
        self.assertEqual(walk.compose(upper_body=held, hands=hands).body_targets,
                         {**walk.legs, **walk.swing, **held})
        for body, fingers in (({}, hands), (upper, {}), (upper, {**hands, "right": hands["left"]}),
                              (upper, {**hands, "left": {}}), ({**upper, LEG_JOINTS[0]: 0.}, hands),
                              ({**upper, "missing_joint": 0.}, hands), ({**upper, SWING_JOINTS[0]: np.nan}, hands)):
            with self.assertRaises(ValueError):
                walk.compose(upper_body=body, hands=fingers)
