"""Walker single-action protocol, geometry and offline Scene13 execution."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import os
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

if not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.tienkung.kinematics import UnreachablePath
from atlas_harness.adapters.tienkung.scene13 import Scene13Simulation
from atlas_harness.adapters.walker import Walker, WalkerController, WalkerModel
from atlas_harness.adapters.walker.decision import _valid, run_task
from atlas_harness.adapters.walker.manipulation import Manipulation
from atlas_harness.adapters.walker.stance import StanceGuard
from atlas_harness.app.cli import build_parser
from atlas_harness.app.walker import DRAWER, FRIDGE, ROOT, WALKER_URDF, _run_walker, _validate
from atlas_harness.core.geometry import yaw_quaternion
from atlas_harness.core.grounding import RgbdFrame
from atlas_harness.core.vlm_agent import ModelResponse

from atlas_harness.app.walker import WALKER_MODEL as MODEL
DONE = dict(status='success', message='offline fixture complete')
MEASURE = dict(status='proposal', action='measure', frame_id=12, box=[1, 1, 10, 10], kind='surface')
ADJUST = dict(status='proposal', action='adjust', xy=[-.16, -.24])
HOME = dict(status='proposal', action='home', side='both')


def reach(ref, delta, *, side='left', tool='hook', preview=False, path='auto'):
    return dict(status='proposal', action='reach', targets={side: dict(ref=ref, delta=delta, tool=tool)},
                preview=preview, path=path)


class ManipulationTests(unittest.TestCase):
    def setUp(self):
        q = yaw_quaternion(np.pi/2)
        state = SimpleNamespace(sim_time_s=.24, root_position_w=np.array([10., 5., 1.]), root_quaternion_wxyz=q,
                                body_pose_w={f'{s}_tcp_link': (np.array([10., 5.2, .9]), q) for s in ('left', 'right')})
        self.frame = RgbdFrame(12, 3, 1, .24, np.zeros((12, 12, 3), np.uint8), np.ones((12, 12)),
                               np.array([[200., 0., 5.], [0., 200., 5.], [0., 0., 1.]]),
                               np.array([9.7, 5.4, -.2]), np.array([1., 0., 0., 0.]))
        self.walker = Mock(standing=True, controlled_arms=(), head_target=(0., 0., 0.), _episode=3,
                           arms_home=True, arm_return_errors={'left': .04, 'right': .04})
        self.walker.state.return_value = state
        self.walker.look.return_value = self.frame
        self.tools = Manipulation(self.walker)
        self.tools.clearance = Mock(preview_warning=None)
        self.tools.clearance.check.return_value = None
        self.walker._plan_reach.return_value = ({}, {}, 101)

    def decide(self, *decisions):
        client = Mock()
        client.complete.side_effect = [ModelResponse(content=d) for d in decisions]
        return run_task(self.walker, 'test', client=client, standoff=.9, speed=.22, timeout=36.,
                        cancel=None, on_step=None)

    def test_closed_action_schema(self):
        arm = reach('current', [.1, 0, 0])
        hand = dict(status='proposal', action='hand', side='both', fraction=.6)
        for action in [MEASURE, ADJUST, HOME, arm, hand]:
            self.assertTrue(_valid(action))
            self.assertFalse(_valid(dict(action, velocity=.1)))
        for action in (dict(arm, preview=1), dict(arm, targets={}), dict(arm, path='script'),
                       reach('current', [True, 0, 0]), reach('', [0, 0, 0]), reach('p1', [.3, .01, 0]),
                       reach('p1', [0, 0, 0], side='both'), reach('p1', [0, 0, 0], tool='drawer'),
                       dict(MEASURE, frame_id=True), dict(MEASURE, kind='target'), dict(MEASURE, box=[0., 1, 2, 3]),
                       dict(hand, fraction=np.nan), dict(hand, fraction=True), dict(hand, fraction=1.1),
                       dict(ADJUST, xy=[0, 0]), dict(ADJUST, xy=[np.inf, 0]), dict(ADJUST, xy=[.3, .3]),
                       dict(ADJUST, xy=[0, .2, 0]), dict(HOME, side='waist')):
            with self.subTest(action=action):
                self.assertFalse(_valid(action))

    def test_matching_frame_and_depth_required(self):
        for name, value in [('frame_id', 13), ('timestamp', .26), ('timestamp', np.nan),
                            ('episode_id', 4), ('spec_version', 2)]:
            result = self.tools.measure(MEASURE, replace(self.frame, **{name: value}))
            self.assertEqual(result['reason'], 'frame_mismatch')
        for box in [[-1, 0, 3, 3], [0, 0, 13, 12], [8, 5, 2, 10]]:
            self.assertFalse(self.tools.measure(dict(MEASURE, box=box), self.frame)['points'])
        for depth in (0., np.nan, np.inf, 4.):
            frame = replace(self.frame, depth=np.full((12, 12), depth))
            self.assertFalse(self.tools.measure(MEASURE, frame)['points'])
        self.assertEqual(self.tools.anchors, {})
        self.walker._follow_reach.assert_not_called()

    def test_relative_measurement_and_preview_keep_same_physics_tick(self):
        point, = self.tools.measure(MEASURE, self.frame)['points']
        np.testing.assert_allclose(point['xyz'], [.4, .3, -.2])
        d = reach(point['ref'], [.1, -.05, 0.], preview=True)
        self.assertEqual(self.tools.reach(d, None), dict(executed=False, reason='feasible', motion_ticks=101))
        targets, grips, _, _ = self.walker._plan_reach.call_args.args
        np.testing.assert_allclose(targets['left'].xyz, [9.75, 5.5, .8])
        self.assertEqual(grips, {'left': .7})
        self.assertEqual(Manipulation(self.walker).reach(d, None)['reason'], 'unknown_reference')
        self.walker._follow_reach.assert_not_called()

    def test_multi_instance_measurement_and_clipping(self):
        rgb = np.full((32, 128, 3), 200, np.uint8)
        rgb[10:14, 8:48] = 15
        rgb[10:14, 70:110] = 15
        rgb[4:25, 109:111] = 15
        frame = replace(self.frame, rgb=rgb, depth=np.ones((32, 128)))
        d = dict(MEASURE, box=[0, 0, 128, 32], kind='bar')
        points = self.tools.measure(d, frame)['points']
        self.assertEqual({p['ref'] for p in points}, {'p1', 'p2'})
        self.assertFalse(self.tools.measure(dict(d, box=[15, 0, 60, 32]), frame)['points'])
        self.walker._plan_reach.assert_not_called()

    def test_anchors_expire_after_interrupted_travel_and_navigation(self):
        self.walker.adjust_stance.return_value = dict(duration=.3, reason='missing_depth', reached=False,
            depth_frames=5, alternatives=[], position_error_m=.13, brake_distance_m=.08)
        nav = dict(status='proposal', action='navigate', target='nearest box')
        self.walker.navigate_to.return_value = dict(verified=False, reason='lost')
        for travel in (ADJUST, nav):
            result = self.decide(MEASURE, travel, reach('p1', [0, 0, 0]), DONE)
            self.assertEqual(result['steps'][-1]['feedback']['reason'], 'unknown_reference')
        self.walker._plan_reach.assert_not_called()

    def test_arm_ownership_blocks_both_types_of_travel(self):
        self.walker.controlled_arms = ('left',)
        nav = dict(status='proposal', action='navigate', target='nearest box')
        result = self.decide(ADJUST, nav, DONE)
        for step in result['steps']:
            self.assertEqual(step['feedback'], dict(executed=False, reason='return_arms_before_travel'))
        self.walker.adjust_stance.assert_not_called()
        self.walker.navigate_to.assert_not_called()
        self.walker.home.assert_not_called()

    def test_released_but_obstructed_wrist_blocks_travel(self):
        self.walker.arms_home = False
        self.walker.arm_return_errors['left'] = .79
        self.walker._home_targets.return_value = {}
        nav = dict(status='proposal', action='navigate', target='nearest box')
        result = self.decide(HOME, ADJUST, nav, DONE)
        home, adjust, navigate = result['steps']
        self.assertTrue(home['feedback']['executed'])
        self.assertFalse(home['feedback']['controlled_arms'])
        self.assertFalse(home['feedback']['arms_home'])
        self.assertEqual(home['feedback']['return_error_rad']['left'], .79)
        for step in (adjust, navigate):
            self.assertEqual(step['feedback']['reason'], 'arm_return_incomplete')
        self.walker.adjust_stance.assert_not_called()
        self.walker.navigate_to.assert_not_called()

    def test_finger_feedback_and_return_collision(self):
        self.walker.gripper.return_value = {'right': {'index': .6}}
        result = self.decide(dict(status='proposal', action='hand', side='right', fraction=.5), DONE)
        self.walker.gripper.assert_called_once_with('right', .5)
        self.assertIn('joint_positions', result['steps'][0]['feedback'])
        self.tools.clearance.check.return_value = ['wrist', 'pelvis']
        self.assertEqual(self.tools.home('both', None)['reason'], 'self_clearance')
        self.walker.home.assert_not_called()

    def test_dual_arm_rejection_and_post_command_fault(self):
        d = reach('current', [0, .05, 0], tool='tcp')
        d['targets']['right'] = dict(ref='current', delta=[0, -.05, 0], tool='tcp')
        self.walker._plan_reach.side_effect = UnreachablePath('right target unreachable')
        self.assertEqual(self.tools.reach(d, None)['reason'], 'unreachable_path')
        targets = self.walker._plan_reach.call_args.args[0]
        self.assertEqual(set(targets), {'left', 'right'})
        np.testing.assert_allclose(targets['right'].xyz, [10.05, 5.2, .9])
        self.walker._follow_reach.assert_not_called()
        self.walker._plan_reach.side_effect = None
        self.walker._follow_reach.side_effect = ValueError('lost control')
        with self.assertRaisesRegex(ValueError, 'lost control'):
            self.tools.reach(d, None)

    def test_cancel_during_preflight_does_not_dispatch(self):
        event = Event()
        self.tools.clearance.check.side_effect = lambda *args: event.set()
        d = reach('current', [0, .01, 0], tool='tcp')
        self.assertEqual(self.tools.reach(d, event)['reason'], 'cancelled')
        self.walker._follow_reach.assert_not_called()
        self.assertEqual(self.tools.home('both', event)['reason'], 'cancelled')
        self.walker.home.assert_not_called()

    def test_cli_does_not_accept_model_claim_as_drawer_score(self):
        parser = build_parser()
        args = parser.parse_args(['walker', '--demo', 'manipulation'])
        _validate(args)
        self.assertEqual(args.task, DRAWER)
        self.assertIsNone(args.local_vlm)
        with self.assertRaises(ValueError):
            _validate(parser.parse_args(['walker', '--demo', 'drawer', '--task', FRIDGE]))
        with self.assertRaises(ValueError):
            _validate(parser.parse_args(['walker', '--demo', 'manipulation', '--task', 'flat']))
        sim = Mock()
        self.walker.run_task.return_value = dict(status='success', model_status='success', standing=True)
        sim.evaluate_task_geometry.return_value = dict(status='complete', geometry_success=False)
        out = StringIO()
        with redirect_stdout(out), self.assertRaisesRegex(RuntimeError, 'hold criteria'):
            _run_walker(args, self.walker, sim, client=Mock())
        verdict = json.loads(out.getvalue())
        self.assertEqual(verdict['model_status'], 'success')
        self.assertFalse(verdict['scene_evaluation']['geometry_success'])
        sim.evaluate_task_geometry.return_value = dict(status='complete', geometry_success=True)
        self.walker.arms_home = False
        with redirect_stdout(StringIO()), self.assertRaisesRegex(RuntimeError, 'return both arms'):
            _run_walker(args, self.walker, sim, client=Mock())


@unittest.skipUnless(WALKER_URDF.is_file() and MODEL.is_file(), 'requires Walker and ONNX assets')
class KitchenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tienkung_velocity import VelocityController
        pro = WalkerModel(WALKER_URDF)
        cls.sim = Scene13Simulation(ROOT, DRAWER, pro)
        cls.addClassCleanup(cls.sim.close)
        cls.walker = Walker(SimExecution(cls.sim), WalkerController(VelocityController(str(MODEL))), pro)

    def setUp(self):
        self.walker.begin_episode()
        self.walker.posture(head=(0., .36, 0.))

    def test_survey_rejects_near_obstacle_and_blind_landing(self):
        for xy, reason in [([.15, 0.], 'swept_obstacle'), ([-.2, 0.], 'unobserved_landing')]:
            result = self.walker.adjust_stance(xy)
            self.assertEqual(result['reason'], reason)
            self.assertEqual(result['duration'], 0.)
            self.assertTrue(self.walker.standing)
            self.assertTrue(result['alternatives'])
            self.assertTrue(all(x < 0 for x, y in result['alternatives']))

    def test_missing_depth_brakes_mid_step(self):
        original = self.walker.look
        def capture():
            if self.walker.mode == 'walking':
                raise RuntimeError('camera failed')
            return original()
        with patch.object(self.walker, 'look', capture):
            result = self.walker.adjust_stance(ADJUST['xy'])
        self.assertEqual(result['reason'], 'missing_depth')
        self.assertIn('walking', result['modes'])
        self.assertGreater(result['brake_s'], 0.)
        self.assertFalse(result['reached'])
        self.assertTrue(self.walker.standing)

    def test_new_obstacle_and_outside_survey(self):
        state = self.walker.state()
        guard = StanceGuard(state, np.array([*state.root_position_w[:2], 0.]))
        with patch.object(guard, '_observe', return_value=(None, np.array([[.19, .1]]))):
            guard.update(self.walker, 15)
            self.assertEqual(guard.reason, 'swept_obstacle')
            guard.start[2] += .2
            guard.update(self.walker, 30)
            self.assertEqual(guard.reason, 'outside_survey')

    def test_measured_foot_outside_support(self):
        state = self.walker.state()
        guard = StanceGuard(state, np.array([*state.root_position_w[:2], 0.]))
        guard._support(np.empty((0, 2)))
        self.assertTrue(guard._supported(state))
        poses = dict(state.body_pose_w)
        xyz, q = poses['ankle_roll_r_link']
        poses['ankle_roll_r_link'] = xyz + [0., -.55, 0.], q
        self.assertFalse(guard._supported(SimpleNamespace(body_pose_w=poses)))

    def test_home_check_uses_measured_wrist_by_name(self):
        self.assertTrue(self.walker.arms_home)
        state = self.walker.state()
        positions = state.joint_position.copy()
        wrist = 'wrist_pitch_l_joint'
        positions[state.joint_names.index(wrist)] = self.walker._last[wrist] - .79
        blocked = SimpleNamespace(joint_names=state.joint_names[::-1], joint_position=positions[::-1])
        with patch.object(self.walker, 'state', return_value=blocked):
            self.assertFalse(self.walker.controlled_arms)
            self.assertFalse(self.walker.arms_home)
            self.assertAlmostEqual(self.walker.arm_return_errors['left'], .79)
            self.assertLess(self.walker.arm_return_errors['right'], .12)

    def test_dual_ik_preflight_then_synchronized_execution(self):
        arms = {s: dict(ref='current', delta=[0., 0., .02], tool='tcp') for s in ('left', 'right')}
        move = dict(status='proposal', action='reach', targets=arms, path='auto', preview=False)
        tools = Manipulation(self.walker)
        tools.anchors['far'] = self.walker.state().root_position_w + [0., 3., 0.]
        rejected = dict(move, targets=dict(arms, right=dict(arms['right'], ref='far')))
        start = self.walker.state()
        self.assertEqual(tools.reach(rejected, None)['reason'], 'unreachable_path')
        self.assertIs(self.walker.state(), start)
        self.assertFalse(self.walker.controlled_arms)
        result = tools.reach(move, None)
        self.assertTrue(result['executed'], result)
        self.assertEqual(set(result['arms']), {'left', 'right'})
        self.assertTrue(all(arm['reached'] for arm in result['arms'].values()))
        self.assertTrue(tools.home('both', None)['executed'])
        self.assertFalse(self.walker.controlled_arms)
        self.assertTrue(self.walker.standing)

    def test_original_scene_single_action_fixture(self):
        # Only this offline client knows the test sequence. Points come from
        # measurements, and only the test reads the evaluator, after run_task.
        def commands():
            state = yield
            def bar():
                return dict(MEASURE, frame_id=state['views'][-1]['frame_id'], box=[5, 200, 610, 465], kind='bar')
            state = yield bar()
            points = state['history'][-1]['feedback']['points']
            self.assertGreaterEqual(len(points), 2)
            original = min(points, key=lambda p: abs(p['xyz'][1]))['ref']
            state = yield reach(original, [0, 0, 0])
            state = yield ADJUST
            self.assertFalse(state['static_refs'])
            state = yield bar()
            points = state['history'][-1]['feedback']['points']
            ref = min(points, key=lambda p: abs(p['xyz'][1]-.24))['ref']
            self.assertNotEqual(original, ref)
            state = yield reach(ref, [-.08, 0, .06], preview=True)
            state = yield reach(ref, [-.08, 0, .06])
            self.assertEqual(state['controlled_arms'], ['left'])
            self.assertEqual(state['views'][0]['view'], 'before_reach')
            for source, delta in [(ref, [0, 0, .05]), (ref, [0, 0, 0]), ('current', [-.15, 0, 0]),
                                  ('current', [0, 0, .06]), ('current', [-.02, .12, 0])]:
                state = yield reach(source, delta, path='line')
            state = yield HOME
            self.assertFalse(state['controlled_arms'])
            yield DONE

        actions = commands()
        next(actions)
        contexts = []
        def complete(messages, tools, **kwargs):
            text, *images = messages[1]['content']
            context = json.loads(text['text'])
            contexts.append(context)
            self.assertEqual(context['image_wh'], [640, 480])
            self.assertEqual([i['frame_id'] for i in images], [i['frame_id'] for i in context['views']])
            self.assertTrue(all(i['scope'] == 'robot_rgb' for i in images))
            for key in ('scene_evaluation', 'locomanilab', 'geometry_success', 'open_fraction', 'target_joint',
                        'pose_w', 'position_w', 'depth_m', str(ROOT)):
                self.assertNotIn(key, text['text'])
            return ModelResponse(content=actions.send(context))

        client = Mock()
        client.complete.side_effect = complete
        with patch.object(self.sim, 'evaluate_task_geometry', side_effect=AssertionError('early evaluation')):
            result = self.walker.run_task('test', client=client)
        self.assertEqual(result['status'], 'success', result['message'])
        steps = result['steps']
        self.assertEqual(steps[1]['feedback']['reason'], 'self_clearance')
        self.assertEqual(steps[1]['frame_id'], steps[2]['frame_id'])
        self.assertTrue(steps[2]['feedback']['reached'])
        self.assertEqual(steps[4]['feedback']['reason'], 'feasible')
        self.assertEqual(steps[4]['frame_id'], steps[5]['frame_id'])
        for step in steps[5:-1]:
            self.assertTrue(step['feedback']['executed'])
            self.assertEqual(len(step['feedback']['arms']['left']['joints']), 6)
        self.assertTrue(all(step['standing'] for step in steps))
        self.assertEqual(len(contexts), len(steps)+1)
        self.assertTrue(self.walker.standing)
        self.assertFalse(self.walker.controlled_arms)
        self.assertTrue(self.sim.evaluate_task_geometry()['geometry_success'])


if __name__ == '__main__':
    unittest.main()
