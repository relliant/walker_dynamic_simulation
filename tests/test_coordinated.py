"""Walker simulation API, control handovers and physical Scene13 drawer regression."""
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

if not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.tienkung import SWING_JOINTS
from atlas_harness.adapters.tienkung.kinematics import ARMS, rotation_error, tcp_pose
from atlas_harness.adapters.walker import ArmTarget, CONTROL_DT, Walker, WalkerController, WalkerModel, WalkerSimulation
from atlas_harness.core.geometry import quaternion_yaw
from atlas_harness.adapters.tienkung.scene13 import Scene13Simulation
from atlas_harness.app.walker import WALKER_URDF, ROOT
from atlas_harness.app.walker_drawer import locate_handle, open_drawer

from atlas_harness.app.walker import WALKER_MODEL as MODEL


class WalkerInterfaceTests(unittest.TestCase):
    def test_public_and_legacy_names(self):
        from atlas_harness.adapters.tienkung.robot import ProRobot
        from atlas_harness.app.cli import build_parser
        from atlas_harness.app.walker import PRO_URDF
        from atlas_harness.app.walker import _validate
        self.assertIs(ProRobot, Walker)
        self.assertEqual(PRO_URDF, WALKER_URDF)
        parser = build_parser()
        args = parser.parse_args(['walker', '--dock', '.4', '-.1', '.05'])
        _validate(args)
        self.assertEqual((args.robot, args.task, args.dock), ('walker', 'flat', [.4, -.1, .05]))
        for invalid in (['walker', '--dock-world', '1', '0', '0', '--seconds', '1'],
                        ['walker', '--speed', '.2']):
            with self.assertRaises(ValueError):
                _validate(parser.parse_args(invalid))

    def test_relative_transform_and_wrapped_heading(self):
        from atlas_harness.adapters.walker.navigation import world_goal
        goal = world_goal(np.array([2., 1., np.pi/2]), (.2, -.3, np.pi))
        np.testing.assert_allclose(goal, [2.3, 1.2, -np.pi/2], atol=1e-12)


def make_walker(sim, on_tick=None):
    from tienkung_velocity import VelocityController
    return Walker(SimExecution(sim), WalkerController(VelocityController(str(MODEL))),
                  sim.pro, on_tick=on_tick)


@unittest.skipUnless(WALKER_URDF.is_file() and MODEL.is_file(), 'requires Walker URDF and ONNX deployment')
class CoordinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = WalkerSimulation(WALKER_URDF)

    def setUp(self):
        self.walker = make_walker(self.sim)
        self.start = self.walker.begin_episode()

    def test_both_chains_under_measured_waist_with_offset(self):
        r = self.walker
        state = r.posture(waist=.16, head=(.05, .2, 0.))
        offset = [.01, -.03, -.155]
        kin = r.kin
        kin.sync(replace(state, joint_names=state.joint_names[::-1], joint_position=state.joint_position[::-1],
                         joint_velocity=state.joint_velocity[::-1]))
        for side in ARMS:
            q = kin.angles(side)
            pos, rot = kin.fk(side, q, offset)
            xyz, quat = tcp_pose(state, side, offset)
            np.testing.assert_allclose(pos, xyz, atol=1e-9)
            np.testing.assert_allclose(rotation_error(rot, quat), 0., atol=1e-9)
            jac = kin.jacobian(side, q, offset)
            self.assertEqual(np.linalg.matrix_rank(jac), 6)
            for i, dq in enumerate(np.eye(7)*1e-6):
                p1, q1 = kin.fk(side, q + dq, offset)
                p2, q2 = kin.fk(side, q - dq, offset)
                numeric = np.r_[p1 - p2, rotation_error(q1, q2)] / 2e-6
                np.testing.assert_allclose(numeric, jac[:, i], atol=1e-7)
            goal, rotation = kin.fk(side, q + [.04, .03, -.05, -.17, -.1, .08, -.11], offset)
            solution = kin.solve(side, goal, quat=-rotation, offset=offset, seed=q)
            self.assertTrue(np.all((kin.limits[side][0] <= solution) & (solution <= kin.limits[side][1])))
            p, actual = kin.fk(side, solution, offset)
            self.assertLess(np.linalg.norm(p-goal), .0002)
            self.assertLess(np.linalg.norm(rotation_error(rotation, actual)), .001)

    def test_atomic_preflight_and_rejections(self):
        r = self.walker
        q, ctrl = self.sim.data.qpos.copy(), self.sim.data.ctrl.copy()
        valid = ArmTarget(tcp_pose(self.start, 'left')[0] + [.04, 0., .025])
        with patch.object(r.controller, 'step', wraps=r.controller.step) as step:
            self.assertTrue(r.goto('left', by=[.04, 0., .025], path='line', dry_run=True)['reachable'])
            invalid = [lambda: r.reach({'left': valid, 'right': ArmTarget((1.4, 0., 1.))}, grips={'left': 0.}),
                       lambda: r.goto('left', quat=[0.]*4), lambda: r.goto('left', [0.]*3, by=[0.]*3),
                       lambda: r.goto('left', [np.nan, 0., 0.]), lambda: r.gripper('bad', 'open'),
                       lambda: r.gripper('left', True), lambda: r.hands({'left': .2, 'right': 2.}),
                       lambda: r.move(.31, duration=1.), lambda: r.move(.15, duration=.51),
                       lambda: r.move(.15, duration=.3, grips={'left': 'close'}),
                       lambda: r.move(0., duration=1.), lambda: r.posture(head=(0., 1., 0.))]
            for call in invalid:
                with self.assertRaises(ValueError):
                    call()
            step.assert_not_called()
        np.testing.assert_array_equal(q, self.sim.data.qpos)
        np.testing.assert_array_equal(ctrl, self.sim.data.ctrl)
        self.assertEqual(r.controlled_arms, ())
        self.assertIs(r.state(), self.start)
        self.assertAlmostEqual(r.wait(1).sim_time_s, self.start.sim_time_s + CONTROL_DT)

    def test_dual_reach_independent_release_then_concurrent_head_and_hand(self):
        r = self.walker
        targets = {side: ArmTarget(tcp_pose(self.start, side)[0] + [.09, 0., .06]) for side in ARMS}
        result = r.reach(targets, grips={'left': 'close', 'right': .4})
        for side in ARMS:
            self.assertTrue(result[side]['reached'])
            self.assertLess(result[side]['lag_mm'], 2.)
        q = dict(zip(r.state().joint_names, r.state().joint_position, strict=True))
        self.assertAlmostEqual(q['left_index_1_joint'], 1.15, delta=.01)
        self.assertAlmostEqual(q['right_index_1_joint'], .69, delta=.01)
        r.home('left')
        self.assertEqual(r.controlled_arms, ('right',))
        self.assertLess(np.linalg.norm(tcp_pose(r.state(), 'right')[0] - targets['right'].xyz), .005)
        with self.assertRaisesRegex(RuntimeError, 'home'):
            r.move(-.15, duration=1.5)
        r.home()
        measured = r.gripper('both', 'open')
        self.assertLess(abs(measured['left']['left_middle_2_joint']), .01)
        walking = []

        def observe(state):
            if r.mode == 'walking':
                angles = dict(zip(state.joint_names, state.joint_position, strict=True))
                walking.append((angles['head_pitch_joint'], angles['left_index_1_joint']))
                self.assertEqual(r.controlled_arms, ())
                for name in SWING_JOINTS:
                    self.assertEqual(self.sim.data.actuator(name).ctrl[0], r._swing[name])

        r.on_tick = observe
        move = r.move(-.15, duration=1.5, head=(.1, .1, 0.), grips={'left': .8})
        self.assertIn('braking', move['modes'])
        self.assertGreater(np.ptp(walking, axis=0).min(), .06)
        self.assertLess(move['delta_w'][0], -.1)
        self.assertTrue(r.standing)

    def test_independent_fingers_and_chained_limits(self):
        r = self.walker
        names = r.pro.active_hands['right']
        angles = dict(zip(names, (.4, .22, .55, .18, .36, .7), strict=True))
        with self.assertRaisesRegex(ValueError, 'thumb_3'):
            r.hands({'right': {**angles, 'right_thumb_2_joint': .45}})
        self.assertIs(r.state(), self.start)
        measured = r.hands({'right': angles})['right']
        for name, q in r.pro.hand_targets('right', angles).items():
            self.assertAlmostEqual(measured[name], q, delta=.01, msg=name)

    def test_forward_braking_with_walker_travel_posture(self):
        for vx in (.10, .20, .30):
            with self.subTest(vx=vx):
                r = self.walker
                r.begin_episode()
                result = r.move(vx, duration=2.)
                self.assertGreater(result['delta_w'][0], .1)
                self.assertLess(abs(result['delta_w'][1]), .08)
                self.assertTrue(r.standing)
                for side in ('l', 'r'):
                    for axis in ('pitch', 'roll'):
                        self.assertEqual(self.sim.data.actuator(f'wrist_{axis}_{side}_joint').ctrl[0], 0.)
                r.wait(100)
                self.assertTrue(r.standing)

    def test_long_forward_brake_and_restart_without_reset(self):
        walker = self.walker
        times = [self.start.sim_time_s]
        positions = []

        def observe(state):
            times.append(state.sim_time_s)
            positions.append((walker.mode, state.root_position_w.copy()))

        walker.on_tick = observe
        for vx, seconds in ((.30, 15.), (.20, 6.)):
            positions.clear()
            move = walker.move(vx, duration=seconds)
            first = next(i for i, (mode, _) in enumerate(positions) if mode == 'walking')
            braking = first + round(seconds / CONTROL_DT) - 1
            stopped = braking + round(move['brake_s'] / CONTROL_DT)
            delta = positions[stopped][1] - positions[braking][1]
            np.testing.assert_allclose(move['brake_delta_w'], delta, atol=1e-9)
            self.assertAlmostEqual(move['brake_distance_m'], np.linalg.norm(delta[:2]))
            self.assertTrue(0.05 < move['brake_distance_m'] < .40)
            self.assertEqual(move['duration'], seconds)
            self.assertGreater(move['decel_s'], 0.)
            self.assertGreater(move['brake_s'], move['decel_s'])
            self.assertIn('braking', move['modes'])
            self.assertEqual(move['modes'][-1], 'standing')
            self.assertAlmostEqual(move['delta_w'][0], vx * seconds, delta=.2)
            self.assertLess(abs(move['delta_w'][1]), .06)
            self.assertTrue(walker.standing)
            end = walker.state().root_position_w.copy()
            walker.wait(100)
            self.assertTrue(walker.standing)
            self.assertLess(np.linalg.norm(walker.state().root_position_w - end), .005)
        np.testing.assert_allclose(np.diff(times), CONTROL_DT, atol=1e-9)

    def test_dock_preflight_and_already_at_goal(self):
        walker = self.walker
        for kwargs in ({}, dict(target=(0, 0, 0), by=(0, 0, 0)), dict(by=(.1, 0)),
                       dict(by=(0, 0, np.nan)), dict(target=(0, 0, np.inf)), dict(by=(1, 0, 0), speed=.31),
                       dict(by=(1, 0, 0), timeout=0.), dict(by=(1, 0, 0), position_tol=-1.),
                       dict(by=(1, 0, 0), yaw_tol=np.inf)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                walker.dock(**kwargs)
        for kwargs in (dict(vx=.1, duration=np.inf), dict(vx=np.nan, duration=5.),
                       dict(vx=.2, duration=10.001), dict(vx=-.3, duration=4.)):
            with self.assertRaises(ValueError):
                walker.move(**kwargs)
        result = walker.dock(by=(.01, 0., 2*np.pi))
        self.assertTrue(result['reached'])
        self.assertEqual(result['elapsed_s'], 0.)
        self.assertAlmostEqual(result['position_error_m'], .01)
        self.assertAlmostEqual(result['yaw_error_rad'], 0.)
        self.assertIs(walker.state(), self.start)

    def test_relative_dock_then_reach_and_world_dock(self):
        walker = self.walker
        relative = walker.dock(by=(.8, -.14, -.2))
        self.assertTrue(relative['reached'])
        self.assertFalse(relative['timed_out'])
        self.assertLess(relative['position_error_m'], .01)
        self.assertLess(relative['yaw_error_rad'], .01)
        self.assertTrue(walker.goto('left', by=(.07, 0., .04))['reached'])
        with self.assertRaisesRegex(RuntimeError, 'home'):
            walker.dock(by=(.2, 0., 0.))
        walker.home()
        target = np.array([.55, .05, .05])
        world = walker.dock(target)
        state = walker.state()
        self.assertTrue(world['reached'])
        self.assertTrue(walker.standing)
        np.testing.assert_allclose(world['pose_w'], [*state.root_position_w[:2], quaternion_yaw(state.root_quaternion_wxyz)])
        self.assertAlmostEqual(world['position_error_m'], np.linalg.norm(state.root_position_w[:2] - target[:2]))
        self.assertAlmostEqual(world['yaw_error_rad'], abs(quaternion_yaw(state.root_quaternion_wxyz) - target[2]))

    def test_low_speed_dock_tracks_native_rephasing(self):
        result = self.walker.dock(by=(.6, .1, -.2), speed=.10)
        self.assertTrue(result['reached'])
        self.assertTrue(self.walker.standing)
        self.assertLess(result['position_error_m'], .01)
        self.assertLess(result['yaw_error_rad'], .01)

    def test_dock_timeout_brakes_without_reporting_arrival(self):
        result = self.walker.dock(by=(2., .1, .1), timeout=6.)
        self.assertTrue(result['timed_out'])
        self.assertFalse(result['reached'])
        self.assertTrue(self.walker.standing)
        self.assertEqual(result['duration'], 6.)
        self.assertGreater(result['decel_s'], 0.)
        self.assertGreater(result['position_error_m'], .5)
        self.assertAlmostEqual(result['elapsed_s'], self.walker.state().sim_time_s - self.start.sim_time_s)

    def test_standing_requires_quiet_samples_and_fault_requires_reset(self):
        r = self.walker
        send = r.execution.send_command

        def inject(**fields):
            def command(targets):
                send(targets)
                r.execution._observation = replace(r.state(), **fields)
            return patch.object(r.execution, 'send_command', command)

        with inject(root_linear_velocity_w=np.array([.2, .0, .0])):
            r.wait(1)
        self.assertEqual(r.mode, 'standing')
        with self.assertRaisesRegex(RuntimeError, 'standing'):
            r.gripper('left', 'open')
        r.wait(14)
        self.assertFalse(r.standing)
        r.wait(1)
        self.assertTrue(r.standing)
        with inject(fell=True), self.assertRaisesRegex(RuntimeError, 'fell'):
            r.wait(1)
        with self.assertRaisesRegex(RuntimeError, 'new episode'):
            r.wait(1)
        r.begin_episode()
        self.assertTrue(r.standing)


@unittest.skipUnless(WALKER_URDF.is_file() and MODEL.is_file(), 'requires Walker URDF and ONNX deployment')
class DrawerTests(unittest.TestCase):
    def test_camera_physical_hook_and_walk_away(self):
        sim = Scene13Simulation(ROOT, 'locomanilab_open_drawer_scene13', WalkerModel(WALKER_URDF))
        self.addCleanup(sim.close)
        times, contacts, phases = [], set(), {}
        fingertips = {f'left_{digit}_2' for digit in ('index', 'middle', 'ring', 'little')}

        def observe(state):
            times.append(state.sim_time_s)
            self.assertGreater(state.root_position_w[2], .94)
            for pair in sim.data.contact.geom:
                names = {sim.model.body(i).name for i in sim.model.geom_bodyid[pair]}
                if any(n.startswith('drawer_') for n in names):
                    contacts.update(names & fingertips)

        walker = make_walker(sim, observe)
        start = walker.begin_episode()
        self.assertFalse(sim.evaluate_task_geometry()['geometry_success'])
        self.assertFalse(any(n.startswith('drawer_') for n in start.body_pose_w))
        with self.assertRaisesRegex(RuntimeError, 'no horizontal'):
            frame = walker.look()
            locate_handle(replace(frame, rgb=np.full_like(frame.rgb, 255)))
        p = walker.to_world('head', (320, 240))
        np.testing.assert_allclose(walker.to_pixel(p), (320, 240), atol=1e-7)
        with self.assertRaises(ValueError):
            walker.to_world('head', (640, 480))
        self.assertEqual(walker.state().sim_time_s, frame.timestamp)
        self.assertEqual(sim.data.time, start.sim_time_s)
        open_drawer(walker, lambda name, result: phases.update({name: result}))
        self.assertTrue(sim.evaluate_task_geometry()['geometry_success'])
        self.assertEqual(contacts, fingertips)
        position = phases['position']
        self.assertTrue(position['reached'])
        self.assertLess(position['position_error_m'], .02)
        self.assertLess(position['yaw_error_rad'], .02)
        # The drawer task starts facing +Y. Rightward motion is positive world X.
        np.testing.assert_allclose(position['target_w'][:2] - start.root_position_w[:2], [.18, -.20], atol=.001)
        self.assertLess(phases['hook']['lag_mm'], 2.)
        self.assertLess(phases['pull']['lag_mm'], 15.)
        self.assertTrue(phases['clear']['reached'])
        for phase in ('position', 'retreat'):
            self.assertIn('walking', phases[phase]['modes'])
            self.assertIn('braking', phases[phase]['modes'])
            self.assertGreater(np.linalg.norm(phases[phase]['delta_w'][:2]), .15)
        np.testing.assert_allclose(np.diff([0., *times]), CONTROL_DT, atol=1e-9)
        self.assertTrue(walker.standing)
        self.assertEqual(walker.controlled_arms, ())
        self.assertLess(np.linalg.norm(walker.state().root_linear_velocity_w), .025)
        self.assertFalse(sim.reset_episode().fell)
        self.assertFalse(sim.evaluate_task_geometry()['geometry_success'])


if __name__ == '__main__':
    unittest.main()
