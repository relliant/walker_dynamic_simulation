"""Depth, wrist frames, balance and offline hinged-door fixtures for Walker."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

if not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.tienkung.scene13 import Scene13Simulation
from atlas_harness.adapters.walker import Walker, WalkerController, WalkerModel, tcp_pose
from atlas_harness.adapters.walker.clearance import ArmClearance
from atlas_harness.adapters.walker.decision import _valid
from atlas_harness.adapters.walker.manipulation import Manipulation, _tool
from atlas_harness.adapters.walker.measurement import regions
from atlas_harness.app.cli import build_parser
from atlas_harness.app.walker import FRIDGE, OVEN, ROOT, WALKER_URDF, _validate
from atlas_harness.core.grounding import RgbdFrame

from atlas_harness.app.walker import WALKER_MODEL as MODEL


def command(targets, path='line', preview=False):
    return dict(status='proposal', action='reach', targets=targets, path=path, preview=preview)


class RailTests(unittest.TestCase):
    def frame(self, depth, colour=255):
        rgb = np.full((*depth.shape, 3), colour, np.uint8)
        return RgbdFrame(1, 1, 1, .02, rgb, depth, np.array([[250., 0, 60], [0, 250., 40], [0, 0, 1]]),
                         np.zeros(3), np.array([1., 0., 0., 0.]))

    def test_slanted_rails_preserve_local_surface_and_multiple_candidates(self):
        depth = np.ones((80, 200))
        for u in range(200):
            v = 10 + u//12
            depth[v:v+6, u] = .80
            depth[v+30:v+36, u] = .86
        for colour in (0, 255):
            points = list(regions(self.frame(depth, colour), [0, 0, 200, 80], 'horizontal'))
            self.assertEqual(len(points), 2)
            np.testing.assert_allclose([p[2] for _, p in points], [.8, .86])
            self.assertLess(points[0][0][3], points[1][0][1])
        left, = regions(self.frame(depth), [0, 0, 52, 32], 'horizontal')
        self.assertLess(left[1][0], 0)
        self.assertGreater(points[0][1][0], 0)

    def test_curved_vertical_local_patch_and_invalid_edges(self):
        depth = np.ones((160, 90))
        depth[:, 40:50] = .65 + (np.arange(160)[:, None]-80)**2 * .00001
        frame = self.frame(depth)
        (_, point), = regions(frame, [10, 0, 80, 160], 'vertical')
        self.assertAlmostEqual(point[2], .65, places=4)
        for box in ([42, 0, 80, 160], [10, 0, 49, 160], [0, 0, 90, 6]):
            self.assertFalse(list(regions(frame, box, 'vertical')))
        self.assertFalse(list(regions(frame, [0, 0, 90, 160], 'horizontal')))
        for invalid in (np.nan, 0., np.inf):
            depth[:, 39] = invalid
            self.assertFalse(list(regions(frame, [0, 0, 90, 160], 'vertical')))

    def test_rail_gap_does_not_create_anchor_in_empty_space(self):
        depth = np.ones((80, 160))
        depth[30:35, :] = .75
        depth[:, 65:95] = np.nan
        points = list(regions(self.frame(depth), [0, 0, 160, 80], 'horizontal'))
        self.assertEqual(len(points), 2)
        self.assertLessEqual(points[0][0][2], 65)
        self.assertGreaterEqual(points[1][0][0], 95)

    def test_rotation_schema_and_mirrored_hook(self):
        hook = dict(ref='current', tool='hook', delta=[0, 0, 0])
        for value in ([91, 0, 0], [0, 61, 0], [0, 0, -91], [True, 0, 0], [0, None, 0],
                      [0, np.nan, 0], [0, 0, np.inf], [0], None):
            self.assertFalse(_valid(command({'right': dict(hook, rpy_deg=value)})))
        self.assertFalse(_valid(command({'left': dict(hook, tool='tcp', rpy_deg=[0, 0, 0])})))
        self.assertFalse(_valid(command({'left': dict(hook, yaw=1)})))
        for side, roll in (('left', -90), ('right', 90)):
            angles = [roll, 10, -20]
            self.assertTrue(_valid(command({side: dict(hook, rpy_deg=angles)})))
            yaw = .81
            q0, offset = _tool(yaw, side, 'hook', None)
            q, turned = _tool(yaw, side, 'hook', None, angles)
            np.testing.assert_allclose(turned, offset)
            body = Rotation.from_euler('z', yaw)
            initial = body.inv() * Rotation.from_quat(np.roll(q0, -1))
            actual = body.inv() * Rotation.from_quat(np.roll(q, -1))
            expected = Rotation.from_euler('xyz', angles, degrees=True) * initial
            np.testing.assert_allclose(actual.as_matrix(), expected.as_matrix(), atol=1e-12)

    def test_forward_braking_uses_pitch_rate_and_ankle_authority(self):
        state = SimpleNamespace(root_quaternion_wxyz=np.array([np.cos(.011), 0., np.sin(.011), 0.]),
                                root_angular_velocity_body=np.array([0., .07, 0.]))
        ankles = ('ankle_pitch_l_joint', 'ankle_pitch_r_joint')
        robot = SimpleNamespace(state=lambda: state, _last=dict.fromkeys(ankles, .25), _refs={},
                                pro=SimpleNamespace(limits=dict.fromkeys(ankles, (-1.2, np.pi/6, 55.))))
        self.assertIsNone(Walker._reach_limit(robot))
        robot._last[ankles[0]] = .5
        self.assertEqual(Walker._reach_limit(robot), 'tilt_limit')
        state.root_angular_velocity_body[1] *= -1
        self.assertIsNone(Walker._reach_limit(robot))

    def test_lean_prediction_distinguishes_recovery_from_growing_backward_tilt(self):
        state = SimpleNamespace(root_quaternion_wxyz=np.array([np.cos(.017), 0., -np.sin(.017), 0.]),
                                root_angular_velocity_body=np.array([0., -.14, 0.]))
        robot = SimpleNamespace(state=lambda: state, _refs={})
        self.assertEqual(Walker._reach_limit(robot), 'tilt_limit')
        self.assertTrue(Walker._return_unstable(robot))
        state.root_angular_velocity_body[1] *= -1
        self.assertIsNone(Walker._reach_limit(robot))
        self.assertFalse(Walker._return_unstable(robot))

    def test_braking_band_allows_retreat_but_detects_drift_and_new_pairs(self):
        guard = ArmClearance.__new__(ArmClearance)
        guard.measured = lambda gaps: gaps
        guard.links = lambda pair: list(pair)
        a, b = ('wrist', 'hip'), ('finger', 'leg')
        guard.begin_motion({a: .020})
        for gap in (.0199, .021, .023, .0224):
            guard.observe({a: gap})
            self.assertIsNone(guard.warning)
        guard.observe({a: .0218})
        self.assertEqual(guard.warning, dict(links=list(a), gap_mm=21.8))
        guard.begin_motion({a: .022})
        guard.observe({a: .024, b: .031})
        self.assertEqual(guard.warning['links'], list(b))
        with self.assertRaisesRegex(RuntimeError, 'clearance'):
            guard.observe({a: .0049})

    def test_cli_goals_contain_no_motion_or_score(self):
        parser = build_parser()
        for task, name in ((FRIDGE, '冰箱'), (OVEN, '烤箱')):
            args = parser.parse_args(['walker', '--demo', 'manipulation', '--task', task])
            _validate(args)
            self.assertIsNone(args.local_vlm)
            self.assertIn(name, args.instruct)
            self.assertNotRegex(args.instruct, '左|右|抽屉|[0-9]|scene|评分|开度')


@unittest.skipUnless(WALKER_URDF.is_file() and MODEL.is_file(), 'requires Walker and ONNX assets')
class HingedSceneTests(unittest.TestCase):
    def start(self, task):
        from tienkung_velocity import VelocityController
        pro = WalkerModel(WALKER_URDF)
        self.sim = Scene13Simulation(ROOT, task, pro)
        self.addCleanup(self.sim.close)
        controller = WalkerController(VelocityController(str(MODEL)))
        self.walker = Walker(SimExecution(self.sim), controller, pro)
        self.walker.begin_episode()
        self.tools = Manipulation(self.walker)

    def measure(self, kind, box):
        frame = self.walker.look()
        request = dict(status='proposal', action='measure', frame_id=frame.frame_id, box=box, kind=kind)
        self.assertTrue(_valid(request))
        point, = self.tools.measure(request, frame)['points']
        return point['ref']

    def move(self, ref, delta, *, angles=None, path='line', side='left'):
        target = dict(tool='hook', ref=ref, delta=delta)
        if angles is not None:
            target['rpy_deg'] = angles
        request = command({side: target}, path)
        self.assertTrue(_valid(request))
        start = self.walker.state()
        preview = self.tools.reach(dict(request, preview=True), None)
        self.assertEqual(preview['reason'], 'feasible', preview)
        self.assertIs(start, self.walker.state())
        result = self.tools.reach(request, None)
        self.assertTrue(result['executed'], result)
        self.assertTrue(self.walker.standing)
        return result['arms'][side]

    def check_result(self):
        self.assertTrue(self.tools.home('both', None)['arms_home'])
        self.walker.wait(100)
        self.assertTrue(self.walker.standing and self.walker.arms_home)
        self.assertFalse(self.walker._balance_arms)
        self.assertEqual(self.walker._ankle_bias, 0.)
        self.assertTrue(self.sim.evaluate_task_geometry()['geometry_success'])

    def oven_pull(self, box):
        self.start(OVEN)
        self.walker.posture(head=(0., .36, 0.))
        ref = self.measure('horizontal', box)
        self.move(ref, [-.08, 0, .07], path='auto')
        self.move(ref, [.006, 0, .065])
        self.move(ref, [.006, 0, -.006])
        return self.move('current', [-.13, .014, -.055])

    def test_oven_loaded_arm_brakes_and_can_exit(self):
        self.oven_pull([180, 291, 261, 352])
        distances = []
        guard = self.tools.clearance
        self.walker.on_tick = lambda state: distances.extend(guard.measured(state, .05).values())
        result = self.move('current', [-.13, .014, -.077])
        self.assertEqual(result['interrupted'], 'clearance_limit')
        self.assertIn('hip_pitch_l_link', result['links'])
        self.assertFalse(result['reached'])
        # The public gap is rounded to 0.01 mm. Verify crossing with raw FK samples.
        first_inside = next(gap for gap in distances if gap < guard.braking)
        self.assertEqual(result['gap_mm'], round(1000 * first_inside, 2))
        self.assertFalse(self.walker.arms_home)
        escape = self.move('current', [0, 0, .09])
        self.assertTrue(escape['reached'], escape)
        self.assertGreater(min(distances), guard.minimum)
        self.assertFalse(guard.measured(self.walker.state()))

    def test_oven_horizontal_measured_segment_and_release(self):
        first = self.oven_pull([152, 294, 233, 355])
        self.assertNotIn('interrupted', first)
        # World displacement plus residual, in the initial heading frame,
        # reconstructs the request even as the pelvis tilts under load.
        np.testing.assert_allclose(np.add(first['travel'], first['remaining']), [-.13, .014, -.055], atol=1.1e-5)
        self.assertAlmostEqual(np.linalg.norm(first['remaining']) * 1000, first['lag_mm'], delta=.01)
        self.move('current', [-.13, .014, -.077])
        self.move('current', [0, 0, .09])
        self.check_result()

    def test_fridge_measure_again_turn_release_and_reposition(self):
        self.start(FRIDGE)
        original = self.measure('vertical', [280, 190, 388, 390])
        shift = dict(xy=[-.20, -.20])
        self.assertTrue(self.tools.adjust(shift, .22, 36.)['reached'])
        self.assertNotIn(original, self.tools.anchors)
        ref = self.measure('vertical', [176, 232, 276, 329])
        self.move(ref, [.032, .08, 0], angles=[-90, 0, 0], path='auto')
        self.move(ref, [.032, 0, 0], angles=[-90, 0, 0])
        for delta, yaw in [([-.09, .03, 0], -10), ([-.085, .055, 0], -20),
                           ([-.082, .079, 0], -20), ([-.01, .06, 0], -20), ([-.035, .01, .035], 0)]:
            self.move('current', delta, angles=[-90, 0, yaw])
        self.check_result()
        moved = self.tools.adjust(shift, .22, 36.)
        self.assertTrue(moved['reached'], moved)
        self.assertLess(moved['position_error_m'], .02)
        self.assertFalse(self.tools.anchors)
        self.assertTrue(self.walker.arms_home and self.walker.standing)
        self.assertTrue(self.sim.evaluate_task_geometry()['geometry_success'])

    def test_fridge_partial_open_reposition_remeasure_and_switch_hands(self):
        self.start(FRIDGE)

        def shift(xy):
            self.assertTrue(self.walker.arms_home and self.walker.standing)
            result = self.tools.adjust(dict(xy=xy), .22, 36.)
            self.assertTrue(result['reached'], result)
            self.assertLess(result['position_error_m'], .02)
            self.assertFalse(self.tools.anchors)

        shift([-.20, .20])
        right = self.measure('vertical', [371, 235, 473, 326])
        self.move(right, [.032, -.08, 0], angles=[90, 0, 0], path='auto', side='right')
        self.move(right, [.032, 0, 0], angles=[90, 0, 0], side='right')
        for delta, yaw in [([-.09, .03, 0], -10), ([-.085, .055, 0], -20), ([-.06, -.075, .025], -20)]:
            self.move('current', delta, angles=[90, 0, yaw], side='right')
        self.assertTrue(self.tools.home('both', None)['arms_home'])
        self.walker.wait(50)
        # Only the fixture reads the intermediate opening, never the controller.
        opening = (self.sim.data.qpos[self.sim._target] - self.sim._lower) / self.sim._travel
        self.assertTrue(.1 < opening < .5)
        shift([-.20, -.20])
        shift([.20, -.10])
        left = self.measure('vertical', [188, 249, 290, 340])
        self.assertNotEqual(left, right)
        self.move(left, [.03, .08, 0], angles=[-90, 0, 0], path='auto')
        self.move(left, [.03, 0, 0], angles=[-90, 0, 0])
        for delta, yaw in [([-.09, .055, 0], -10), ([-.076, .079, 0], -18), ([-.045, .095, 0], -25),
                           ([-.012, .075, 0], -25), ([-.035, .01, .035], 0)]:
            self.move('current', delta, angles=[-90, 0, yaw])
        self.check_result()

    def test_interrupted_return_retains_ownership_then_releases_one_arm_at_a_time(self):
        self.start(OVEN)
        walker = self.walker
        arms = {s: dict(ref='current', delta=[0., 0., .02], tool='tcp') for s in ('left', 'right')}
        self.tools.reach(command(arms, 'auto'), None)
        with patch.object(walker, '_return_unstable', return_value=True):
            result = self.tools.home('left', None)
        self.assertEqual(result['interrupted'], 'tilt_limit')
        self.assertEqual(set(result['controlled_arms']), set(arms))
        self.assertEqual(set(result['tcp_at']), set(arms))
        self.assertTrue(walker.standing and not walker.arms_home)
        with self.assertRaisesRegex(RuntimeError, 'return arms'):
            walker.adjust_stance([-.2, .2])
        resumed = self.tools.home('left', None)
        self.assertNotIn('interrupted', resumed)
        self.assertEqual(resumed['controlled_arms'], ['right'])
        self.assertIsNotNone(walker._arm_guard)
        self.assertTrue(self.tools.home('both', None)['arms_home'])
        self.assertIsNone(walker._arm_guard)

    def test_clearance_fault_during_settling_is_terminal(self):
        self.start(OVEN)
        walker = self.walker
        target = dict(ref='current', delta=[0., 0., .02], tool='tcp')
        request = command({'left': target}, 'auto')
        ticks = self.tools.reach(dict(request, preview=True), None)['motion_ticks']
        guard = self.tools.clearance
        with patch.object(guard, 'measured', side_effect=[{}] * (ticks + 1) + [{(0, 1): .003}]):
            with self.assertRaisesRegex(RuntimeError, 'clearance'):
                self.tools.reach(request, None)
        self.assertFalse(walker.standing)
        with self.assertRaisesRegex(RuntimeError, 'control fault'):
            walker.wait(1)

    def test_interruption_stops_both_arms_and_finger_interpolation(self):
        self.start(OVEN)
        walker = self.walker
        targets = {s: dict(ref='current', delta=[0., 0., .02], tool='tcp') for s in ('left', 'right')}
        hands = walker._grips({'left': 0., 'right': 0.})
        initial = walker._hands.copy()
        with patch.object(walker, '_reach_limit', return_value='tracking_limit'), \
             patch.object(walker, '_grips', return_value=hands):
            result = self.tools.reach(command(targets, 'auto'), None)
        self.assertTrue(result['executed'] and walker.standing)
        for s in targets:
            self.assertEqual(result['arms'][s]['interrupted'], 'tracking_limit')
            self.assertFalse(result['arms'][s]['reached'])
            np.testing.assert_array_equal(walker._refs[s].dq, np.zeros(7))
            self.assertNotEqual(walker._hands[s], hands[s])
            self.assertNotEqual(walker._hands[s], initial[s])
        side = 'left'
        ref = walker._refs[side]
        point = tcp_pose(walker.state(), side, ref.offset)[0]
        with patch.object(walker, 'state', return_value=SimpleNamespace(root_quaternion_wxyz=[1., .04, 0., 0.])):
            self.assertEqual(walker._reach_limit(), 'tilt_limit')
        with patch('atlas_harness.adapters.walker.robot.tcp_pose', return_value=(point + .2, ref.quat)):
            self.assertEqual(walker._reach_limit(), 'tracking_limit')
