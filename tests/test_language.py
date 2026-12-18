"""Visual goal geometry, Walker's language interface and optional real detector regressions."""
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import os
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

if not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.walker import GroundingDino, Walker, WalkerController, WalkerSimulation
from atlas_harness.adapters.walker.language import parse_instruction
from atlas_harness.app.cli import build_parser
from atlas_harness.app.walker import ROOT, WALKER_DETECTOR, WALKER_URDF, _validate
from atlas_harness.core.grounding import RgbdFrame
from atlas_harness.core.visual_goal import Landmark, landmarks, select_landmark

from atlas_harness.app.walker import WALKER_MODEL as MODEL
SIM = WALKER_URDF.is_file() and MODEL.is_file() and find_spec('tienkung_velocity') is not None
DINO = (WALKER_DETECTOR / 'model.safetensors').is_file() and find_spec('transformers') is not None


class LanguageTests(unittest.TestCase):
    def test_one_landmark(self):
        for words, goal in [('请走到左边的橙色箱子前面！', ('orange box', 'left')),
                            ('前往冰箱', ('refrigerator', None)), ('去最近的箱子前方', ('box', 'nearest')),
                            ('右侧的蓝色盒子', ('blue box', 'right')), ('走到最远的箱子前', ('box', 'farthest')),
                            ('Walk to the closest trash can.', ('trash can', 'nearest')),
                            ('a red suitcase on the right', ('red suitcase', 'right')),
                            ('please navigate to the furthest metal rack', ('metal rack', 'farthest'))]:
            self.assertEqual(parse_instruction(words), goal)

    def test_reject_unsupported_instructions(self):
        for words in ('', None, '别走到冰箱前', '去冰箱然后去抽屉', '不要走', '左边的', '箱子和椅子',
                      'go to', 'go to the', 'left', 'go to the red', 'do not walk to the box',
                      'walk past the box', 'go to the box then turn', 'go to the left box on the right',
                      'walk to the box and the oven', 'pick up the box', 'walk to the box behind the door'):
            with self.subTest(words=words), self.assertRaises(ValueError):
                parse_instruction(words)

    def test_cli(self):
        parser = build_parser()
        args = parser.parse_args(['walker', '--demo', 'language', '--standoff', '1', '--detector-device', 'cpu'])
        _validate(args)
        self.assertEqual(parse_instruction(args.navigate_to), ('orange box', 'farthest'))
        self.assertEqual(len(args.obstacle), 2)
        for invalid in (['walker', '--standoff', '1'], ['walker', '--detector', 'weights'],
                        ['walker', '--navigate-to', 'box', '--seconds', '2'],
                        ['walker', '--demo', 'language', '--obstacle', '1', '1', '1', '1', '1']):
            with self.subTest(args=invalid), self.assertRaises(ValueError):
                _validate(parser.parse_args(invalid))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(['walker', '--navigate-to', 'box', '--dock', '1', '2', '3'])

    def test_local_lazy_import(self):
        subprocess.run([sys.executable, '-I', '-c', 'import sys\n'
                        'from atlas_harness.adapters.walker import GroundingDino, WalkerController\n'
                        'assert not {"torch", "transformers", "mujoco"}.intersection(sys.modules)'], check=True)
        with self.assertRaisesRegex(FileNotFoundError, 'local Grounding DINO'):
            GroundingDino(ROOT / 'missing-detector-weights')

    def test_selection_in_start_frame_and_duplicate_views(self):
        def point(x, y, score=.8):
            return Landmark(np.array([x, y]), score, (10, 10, 30, 30), 1)
        start = np.array([2., 3., np.pi / 2])
        left, right, repeat = point(1., 5.), point(3., 6.), point(1.04, 5., .5)
        scene = [repeat, right, left]
        for selector, expected in [('left', left), ('right', right), ('nearest', left), ('farthest', right)]:
            self.assertIs(select_landmark(scene, start, selector)[0], expected)
        self.assertIs(select_landmark([left, repeat], start, None)[0], left)
        self.assertEqual(select_landmark(scene, start, None)[1], 'ambiguous_target')
        self.assertEqual(select_landmark([left, point(0., 7.)], start, 'left')[1], 'ambiguous_target')
        self.assertEqual(select_landmark([left, point(3., 5.)], start, 'nearest')[1], 'ambiguous_target')
        self.assertEqual(select_landmark([right, point(4., 5.)], start, 'left')[1], 'target_not_found')
        self.assertEqual(select_landmark([], start, None)[1], 'target_not_found')

    def test_surface_color_depth_and_clipping(self):
        frame = RgbdFrame(7, 1, 1, 0., np.full((60, 80, 3), [210, 80, 0], dtype=np.uint8),
                          np.full((60, 80), 1.), np.array([[100., 0., 40.], [0., 100., 30.], [0., 0., 1.]]),
                          np.array([1., 2., 2.]), np.array([0., 1., 0., 0.]))

        def detect(query='orange box', bounds=(25, 15, 56, 46), **kwargs):
            return list(landmarks(frame, query, [(.9, bounds)], 0., **kwargs))
        item, = detect()
        np.testing.assert_allclose(item.xy, [1., 2.])
        self.assertEqual(item.frame_id, 7)
        self.assertFalse(detect('blue box'))
        frame.rgb[:] = [15, 60, 200]
        self.assertTrue(detect('blue box'))
        self.assertFalse(detect('orange box'))
        self.assertFalse(detect('box', (0, 0, 76, 58)))
        self.assertTrue(detect('box', (0, 0, 76, 58), verifying=True))
        self.assertFalse(detect('box', (0, 5, 24, 55), verifying=True))
        for bad in ((0, 0, 81, 55), (10, 20, 5, 25), (1, 1, np.nan, 25)):
            with self.assertRaises(ValueError):
                detect('box', bad)
        for depth in (2., 0., np.nan, 7.):
            frame.depth.fill(depth)
            self.assertFalse(detect('box'))


@unittest.skipUnless(SIM, 'requires Walker assets and native ONNX deployment')
class WalkerLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = WalkerSimulation(WALKER_URDF, obstacles=[(1.2, 0., .6, .72, 1.1)])
        cls.addClassCleanup(cls.sim.close)

    def start(self, sim, detector):
        from tienkung_velocity import VelocityController
        walker = Walker(SimExecution(sim), WalkerController(VelocityController(str(MODEL))), sim.pro,
                        detector=detector)
        walker.begin_episode()
        return walker

    def test_preconditions_before_moving(self):
        walker = self.start(self.sim, None)
        initial = walker.state()
        with self.assertRaisesRegex(ValueError, 'detector'):
            walker.navigate_to('box')
        walker.detector = Mock()
        for options in (dict(speed=.31), dict(standoff=.69), dict(standoff=5.1), dict(standoff=np.nan),
                        dict(timeout=0.), dict(timeout=np.inf), dict(speed=True)):
            with self.assertRaises(ValueError):
                walker.navigate_to('box', **options)
        with self.assertRaises(ValueError):
            walker.navigate_to('不要走到箱子前面')
        walker.detector.boxes.assert_not_called()
        self.assertIs(walker.state(), initial)

    def test_interrupted_scan_restores_head(self):
        detector = Mock()
        walker = self.start(self.sim, detector)
        walker.posture(head=(.17, .05, 0.))
        head = walker.head_target
        detector.boxes.return_value = []
        missing = walker.look()
        missing.depth.fill(np.nan)
        with patch.object(walker, 'look', side_effect=[missing, walker.look(), RuntimeError('camera offline')]):
            for _ in range(2):
                result = walker.navigate_to('box')
                self.assertEqual(result['reason'], 'missing_depth')
                self.assertIsNone(result['navigation'])
                self.assertEqual(walker.head_target, head)
                self.assertTrue(walker.standing)
        detector.boxes.side_effect = [[], RuntimeError('model failed')]
        with self.assertRaisesRegex(RuntimeError, 'model failed'):
            walker.navigate_to('box')
        self.assertEqual(walker.head_target, head)
        self.assertTrue(walker.standing)

    def test_recheck_after_geometric_success(self):
        # Script detector replies only. Actual camera, depth, head motion and navigation are live.
        detector = Mock()
        walker = self.start(self.sim, detector)
        box = [(.9, [193, 180, 455, 469])]
        for last, reason in [([], 'target_lost'), ([(.9, [195, 225, 219, 270])], 'target_mismatch')]:
            with self.subTest(reason=reason):
                detector.boxes.side_effect = [box, [], [], last]
                result = walker.navigate_to('box')
                self.assertTrue(result['navigation']['reached'])
                self.assertFalse(result['reached'] or result['verified'])
                self.assertEqual(result['reason'], reason)
                self.assertTrue(result['standing'])

    @unittest.skipUnless(DINO, 'requires local Grounding DINO and transformers')
    def test_offline_model_wrong_color_absent_category_and_noop(self):
        detector = GroundingDino(WALKER_DETECTOR)
        walker = self.start(self.sim, detector)
        with self.assertRaisesRegex(ValueError, 'text encoder'):
            detector.boxes(walker.image(), 'large ' * 260 + 'box')
        for words in ('蓝色箱子', '前往冰箱'):
            result = walker.navigate_to(words)
            self.assertEqual(result['reason'], 'target_not_found')
            self.assertIsNone(result['navigation'])
        result = walker.navigate_to('橙色箱子')
        self.assertTrue(result['verified'] and result['reached'])
        self.assertEqual(result['reason'], 'already_there')
        self.assertEqual(result['navigation']['duration'], 0.)

    @unittest.skipUnless(DINO, 'requires local Grounding DINO and transformers')
    def test_offline_model_detour_recheck_and_arm_handoff(self):
        sim = WalkerSimulation(WALKER_URDF, obstacles=[(1.75, -.12, .50, .60, .66), (4.6, .35, .60, .84, 1.24)])
        self.addCleanup(sim.close)
        walker = self.start(sim, GroundingDino(WALKER_DETECTOR))
        ambiguous = walker.navigate_to('走到橙色箱子前面')
        self.assertEqual(ambiguous['reason'], 'ambiguous_target')
        self.assertIsNone(ambiguous['navigation'])
        result = walker.navigate_to('走到最远的橙色箱子前面')
        self.assertTrue(result['reached'] and result['verified'] and result['standing'], result)
        self.assertTrue(result['navigation']['detour'])
        self.assertGreater(result['final_frame'], result['source_frame'])
        self.assertAlmostEqual(result['landmark_xy_w'][0], 4.30, delta=.05)
        self.assertAlmostEqual(result['observed_standoff_m'], .9, delta=.05)
        self.assertTrue(walker.goto('left', by=(.06, 0., .03))['reached'])
        with self.assertRaisesRegex(RuntimeError, 'home'):
            walker.navigate_to('box')
        walker.home()
        self.assertEqual(walker.navigate_to('蓝色箱子')['reason'], 'target_not_found')
        self.assertTrue(walker.standing)


if __name__ == '__main__':
    unittest.main()
