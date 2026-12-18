"""Observed floor planning and actual free-root Walker navigation regressions."""
import os
import unittest
from unittest.mock import patch

import numpy as np

if not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.walker import CONTROL_DT, Walker, WalkerController, WalkerSimulation
from atlas_harness.app.cli import build_parser
from atlas_harness.app.walker import ROOT, WALKER_URDF, _validate
from atlas_harness.core.floor_map import FloorMap, _visible
from atlas_harness.core.grounding import RgbdFrame

from atlas_harness.app.walker import WALKER_MODEL as MODEL


class FloorMapTests(unittest.TestCase):
    def test_unknown_floor_and_diagonal_squeeze(self):
        grid = FloorMap([0., 0.], 0.)
        self.assertEqual(grid.route([0., 0.], [2., 0.])[2], 'no_observed_route')
        mask = np.ones((4, 4), dtype=bool)
        self.assertTrue(_visible(mask, (0, 0), (3, 3)))
        mask[0, 1] = False
        self.assertFalse(_visible(mask, (0, 0), (3, 3)))

    def test_metric_depth_self_filter_and_rolling_window(self):
        # An overhead optical frame looks down at a level floor, with a box
        # top 50 cm above it and a simulated arm return in the near field.
        depth = np.full((101, 101), 2.)
        depth[42:60, 84:96] = 1.5
        depth[50, 72] = 1.
        frame = RgbdFrame(1, 1, 1, 0., np.zeros((101, 101, 3), dtype=np.uint8), depth,
                          np.array([[40., 0., 50.], [0., 40., 50.], [0., 0., 1.]]),
                          np.array([0., 0., 2.]), np.array([0., 1., 0., 0.]))
        grid = FloorMap([0., 0.], 0.)
        self.assertTrue(grid.integrate(frame, [0., 0.], [[.55, 0., 1.]]))
        self.assertEqual(grid.route([0., 0.], [1.5, 0.])[2], 'goal_blocked')
        hits = np.argwhere(grid.cells == grid.OCCUPIED)
        self.assertGreater(hits[:, 0].min(), grid.half_size + 10)
        grid.route([.4, 0.], [1.5, 0.])
        np.testing.assert_array_equal(np.argwhere(grid.cells == grid.OCCUPIED), hits - [5, 0])
        self.assertFalse(grid.cells[-5:].any())
        depth.fill(np.nan)
        self.assertFalse(grid.integrate(frame, [.4, 0.]))

    def test_cli_and_scene_only_boxes(self):
        parser = build_parser()
        args = parser.parse_args(['walker', '--navigate-world', '4', '0', '0', '--obstacle', '2', '0', '.5', '.7', '1'])
        _validate(args)
        self.assertEqual(args.task, 'flat')
        self.assertEqual(args.obstacle, [[2., 0., .5, .7, 1.]])
        args = parser.parse_args(['walker', '--demo', 'navigation'])
        _validate(args)
        self.assertTrue(args.obstacle)
        self.assertEqual(args.navigate, (4., 0., 0.))
        for invalid in (['walker', '--task', 'locomanilab_open_drawer_scene13', '--obstacle', '2', '0', '1', '1', '1'],
                        ['walker', '--navigate', '1', '0', '0', '--seconds', '1']):
            with self.assertRaises(ValueError):
                _validate(parser.parse_args(invalid))


@unittest.skipUnless(WALKER_URDF.is_file() and MODEL.is_file(), 'requires Walker assets and ONNX deployment')
class NavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = WalkerSimulation(WALKER_URDF, obstacles=[(1.85, 0., .52, .70, 1.)])
        cls.addClassCleanup(cls.sim.close)

    def setUp(self):
        self._start(self.sim)

    def _start(self, sim):
        from tienkung_velocity import VelocityController
        self.walker = Walker(SimExecution(sim), WalkerController(VelocityController(str(MODEL))), sim.pro)
        self.start = self.walker.begin_episode()
        self.positions = []
        self.contacts = 0
        self.waist_max = 0.
        boxes = {i for i in range(sim.model.ngeom) if sim.model.geom(i).name.startswith('obstacle_')}

        def sample(state):
            self.positions.append([state.sim_time_s, *state.root_position_w[:2]])
            self.contacts += int(any(g in boxes for g in sim.data.contact.geom.flat))
            self.waist_max = max(self.waist_max, abs(sim.data.actuator('body_yaw_joint').ctrl[0]))
        self.walker.on_tick = sample

    def _scene(self, *boxes):
        sim = WalkerSimulation(WALKER_URDF, obstacles=boxes)
        self.addCleanup(sim.close)
        self._start(sim)

    def test_observed_detour_then_arm_takeover(self):
        result = self.walker.navigate(by=(4., 0., 0.))
        self.assertTrue(result['reached'] and result['detour'])
        self.assertEqual(result['reason'], 'arrived')
        self.assertLess(result['position_error_m'], .02)
        self.assertLess(result['yaw_error_rad'], .02)
        self.assertGreater(result['plans'], 10)
        self.assertGreater(result['depth_frames'], result['plans'])
        self.assertTrue(self.walker.standing)
        self.assertTrue(self.walker.goto('left', by=(.06, 0., .03))['reached'])
        with self.assertRaisesRegex(RuntimeError, 'home'):
            self.walker.navigate(by=(1., 0., 0.))
        self.walker.home()
        self.walker.wait(100)
        self.assertTrue(self.walker.standing)
        self.assertEqual(self.contacts, 0)
        t, x, y = np.array(self.positions).T
        np.testing.assert_allclose(np.diff(np.r_[self.start.sim_time_s, t]), CONTROL_DT, atol=1e-8)
        self.assertGreater(np.min(abs(y[abs(x - 1.85) < .26])), .90)

    def test_slow_takeoff_then_navigate_from_new_heading(self):
        self._scene()
        first = self.walker.navigate(by=(1.5, 0., .35), speed=.05)
        self.assertEqual(first['reason'], 'arrived')
        x, y, yaw = first['pose_w']
        second = self.walker.navigate(by=(1., 0., -.25))
        np.testing.assert_allclose(second['target_w'], [x + np.cos(yaw), y + np.sin(yaw), yaw - .25])
        self.assertEqual(second['reason'], 'arrived')
        self.assertTrue(self.walker.standing)

    def test_world_goal_after_two_boxes(self):
        # This trajectory puts a fingertip at the depth discontinuity just
        # before docking. An erroneous return there used to abort the trip.
        self._scene((1.8, 0., .52, .70, 1.), (3.9, -.80, .6, 1.1, 1.2))
        result = self.walker.navigate((5.8, .15, .05))
        self.assertEqual(result['reason'], 'arrived')
        self.assertTrue(result['detour'] and result['reached'] and result['standing'])
        np.testing.assert_allclose(result['target_w'], [5.8, .15, .05])
        self.assertEqual(self.contacts, 0)

    def test_close_front_and_side_prevent_rear_waist_scan(self):
        for box in ((.35, 0., .06, .12, .25), (0., .49, .16, .10, .65)):
            with self.subTest(box=box):
                self._scene(box)
                result = self.walker.navigate(by=(-.85, 0., 0.))
                self.assertEqual(result['reason'], 'insufficient_clearance')
                self.assertEqual(result['duration'], 0.)
                self.assertEqual(self.waist_max, 0.)
                self.assertEqual(self.contacts, 0)
                self.assertTrue(self.walker.standing)

    def test_no_depth_at_start_does_not_move(self):
        frame = self.walker.look()
        frame.depth.fill(np.nan)
        with patch.object(self.walker, 'look', return_value=frame):
            result = self.walker.navigate(by=(4., 0., 0.))
        self.assertEqual(result['reason'], 'missing_depth')
        self.assertFalse(result['reached'])
        self.assertIs(self.walker.state(), self.start)

    def test_navigation_timeout_brakes_and_holds(self):
        result = self.walker.navigate(by=(4., 0., 0.), timeout=2.)
        self.assertEqual(result['reason'], 'timeout')
        self.assertTrue(result['timed_out'])
        self.assertFalse(result['reached'])
        self.assertEqual(result['duration'], 2.)
        self.assertGreater(result['brake_s'], 0.)
        self.walker.wait(100)
        self.assertTrue(self.walker.standing)
        self.assertEqual(self.contacts, 0)

    def test_in_obstacle_goal_never_starts_gait(self):
        result = self.walker.navigate(by=(1.85, 0., 0.))
        self.assertFalse(result['reached'])
        self.assertEqual(result['reason'], 'goal_blocked')
        self.assertNotIn('walking', result['modes'])
        self.assertTrue(self.walker.standing)
        self.assertEqual(self.contacts, 0)

    def test_depth_loss_brakes_and_restores_head(self):
        look = self.walker.look
        calls = 0

        def camera():
            nonlocal calls
            calls += 1
            if calls >= 17:
                raise RuntimeError('camera disconnected')
            return look()
        with patch.object(self.walker, 'look', camera):
            result = self.walker.navigate(by=(4., 0., 0.))
        self.assertFalse(result['reached'])
        self.assertEqual(result['reason'], 'missing_depth')
        self.assertIn('walking', result['modes'])
        self.assertGreater(result['brake_s'], 0.)
        self.assertTrue(self.walker.standing)
        self.assertEqual(self.contacts, 0)
        self.assertEqual(self.sim.data.actuator('head_pitch_joint').ctrl[0], 0.)

    def test_no_motion_or_camera_for_noop_and_invalid_targets(self):
        with patch.object(self.walker, 'look') as camera:
            self.assertEqual(self.walker.navigate(by=(0., 0., 0.))['reason'], 'already_there')
            for kwargs in (dict(by=(1., 0., np.nan)), dict(target=(0., 0., 0.), by=(0., 0., 0.)),
                           dict(by=(1., 0., 0.), timeout=0.), dict(by=(1., 0., 0.), speed=.31)):
                with self.assertRaises(ValueError):
                    self.walker.navigate(**kwargs)
            camera.assert_not_called()
        self.assertIs(self.start, self.walker.state())


if __name__ == '__main__':
    unittest.main()
