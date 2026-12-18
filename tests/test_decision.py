"""Walker model boundary, image history and action dispatch. No external services."""
import base64
from contextlib import redirect_stdout
from email.message import Message
from io import BytesIO, StringIO
import json
import os
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

if not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

from atlas_harness.adapters.responses import ResponsesModelClient
from atlas_harness.adapters.tienkung.scene13 import Scene13Simulation
from atlas_harness.adapters.walker import QwenVision, Walker, WalkerController, WalkerModel
from atlas_harness.adapters.walker.decision import run_task
from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.app.cli import build_parser
from atlas_harness.app.walker import ROOT, WALKER_URDF, FRIDGE, _decision_client, _run_walker, _validate
from atlas_harness.core.vlm_agent import ModelResponse

from atlas_harness.app.walker import WALKER_MODEL as MODEL
LOOK = dict(status='proposal', action='look', view='left')
NAV = dict(status='proposal', action='navigate', target='nearest box')
HAND = dict(status='proposal', action='hand', side='left', opening='close')
DONE = dict(status='success', message='完成')


class Decisions(unittest.TestCase):
    def setUp(self):
        self.walker = Mock(standing=True, head_target=(0., 0., 0.), controlled_arms=(), arms_home=True)
        self.walker.state.return_value = SimpleNamespace(sim_time_s=2.)
        self.frame_id = 0

        def look():
            self.frame_id += 1
            return SimpleNamespace(frame_id=self.frame_id, timestamp=self.frame_id * .02,
                                   rgb=np.full((8, 12, 3), self.frame_id, dtype=np.uint8))

        def posture(*, head):
            self.walker.head_target = head
        self.walker.look.side_effect = look
        self.walker.posture.side_effect = posture
        self.walker.navigate_to.return_value = dict(verified=True, reason='arrived', query='box',
                                                     selector='nearest', observed_standoff_m=.91)
        self.walker.gripper.return_value = {'left': {'index': 1.12}}
        self.client = Mock()
        self.stop = Event()
        self.steps = []

    def decide(self, *outputs):
        self.client.complete.side_effect = [ModelResponse(content=x) for x in outputs]
        return run_task(self.walker, '按条件靠近后合上左手', client=self.client, standoff=.9, speed=.22,
                        timeout=15., cancel=self.stop, on_step=self.steps.append)

    def test_action_feedback_and_stance_views(self):
        result = self.decide(LOOK, NAV, HAND, DONE)
        self.assertTrue(result['navigation_verified'] and result['standing'])
        self.assertEqual(result['model_status'], 'success')
        self.assertEqual(result['steps'], self.steps)
        self.walker.navigate_to.assert_called_once_with('nearest box', standoff=.9, speed=.22, timeout=15.)
        self.walker.gripper.assert_called_once_with('left', 'close')
        self.assertEqual(self.walker.head_target, (0., 0., 0.))
        frames = []
        for i, call in enumerate(self.client.complete.call_args_list):
            messages, tools = call.args
            self.assertFalse(tools)
            text, *images = messages[1]['content']
            context = json.loads(text['text'])
            self.assertEqual(len(context['history']), i)
            self.assertNotIn('obstacles', context)
            self.assertEqual([x['frame_id'] for x in context['views']], [x['frame_id'] for x in images])
            self.assertTrue(all(x['scope'] == 'robot_rgb' for x in images))
            frames.append([x['frame_id'] for x in images])
            data = base64.b64decode(images[-1]['data'], validate=True)
            with Image.open(BytesIO(data)) as rgb:
                self.assertEqual(rgb.getpixel((0, 0)), (i+1,)*3)
        self.assertEqual(frames, [[1], [1, 2], [3], [4]])
        self.assertTrue(context['history'][1]['feedback']['verified'])
        self.assertEqual(context['history'][2]['feedback']['joint_positions']['left']['index'], 1.12)
        self.assertNotIn('base64', json.dumps(result))

    def test_failure_reaches_model_and_cannot_be_reported_as_verified(self):
        self.walker.navigate_to.return_value = dict(reason='target_lost', verified=False, navigation={'reached': True})
        result = self.decide(NAV, DONE)
        self.assertEqual(result['model_status'], 'success')
        self.assertEqual(result['status'], 'unknown')
        self.assertFalse(result['navigation_verified'])
        self.assertEqual(self.steps[0]['feedback']['reason'], 'target_lost')

    def test_unsupported_or_malformed_output_cannot_command_motion(self):
        for output in ('bad JSON', dict(status='proposal', action='move'), dict(LOOK, view='rear'),
                       dict(NAV, speed=1.), dict(NAV, target='box then go to door'), dict(HAND, side='waist'),
                       dict(HAND, opening=.1), dict(DONE, action='navigate'), {'status':'proposal'},
                       {'action': {'tool': 'move', 'arguments': {}}}):
            with self.subTest(output=output):
                self.assertEqual(self.decide(output)['status'], 'error')
        self.walker.posture.assert_not_called()
        self.walker.navigate_to.assert_not_called()
        self.walker.gripper.assert_not_called()

    def test_cancellation_before_and_after_inference(self):
        self.stop.set()
        self.assertEqual(self.decide(NAV)['status'], 'cancelled')
        self.walker.look.assert_not_called()
        self.stop.clear()

        def cancel(*args, **kwargs):
            self.stop.set()
            return ModelResponse(content=NAV)
        self.client.complete.side_effect = cancel
        result = run_task(self.walker, '走到箱子前面', client=self.client, standoff=.9, speed=.22, timeout=10.,
                          cancel=self.stop, on_step=None)
        self.assertEqual(result['status'], 'cancelled')
        self.walker.navigate_to.assert_not_called()

    def test_incomplete_or_unavailable_input_stops(self):
        self.client.complete.side_effect = [ModelResponse(content=NAV, finish_reason='incomplete')]
        result = run_task(self.walker, '找箱子', client=self.client, standoff=.9, speed=.22, timeout=10.,
                          cancel=None, on_step=None)
        self.assertEqual(result['status'], 'error')
        self.walker.look.side_effect = RuntimeError('camera offline')
        self.assertEqual(self.decide(NAV)['status'], 'error')
        self.walker.navigate_to.assert_not_called()

    def test_observe_and_hand_do_not_require_local_models(self):
        self.walker.detector = None
        self.assertEqual(self.decide(LOOK, HAND, DONE)['status'], 'success')
        self.assertEqual(self.decide(NAV)['status'], 'error')
        self.walker.navigate_to.assert_not_called()
        self.walker.posture.assert_called_once()

    def test_fault_is_terminal(self):
        self.walker.navigate_to.side_effect = RuntimeError('fall')
        with self.assertRaisesRegex(RuntimeError, 'fall'):
            self.decide(NAV, HAND)
        self.assertEqual(self.client.complete.call_count, 1)
        self.walker.gripper.assert_not_called()

    def test_cli_and_lazy_import(self):
        parser = build_parser()
        args = parser.parse_args(['walker', '--demo', 'decision'])
        _validate(args)
        self.assertTrue(args.instruct)
        self.assertEqual(args.task, FRIDGE)
        self.assertIsNone(args.obstacle)
        self.assertIsNone(args.local_vlm)
        self.assertIsNone(args.navigate_to)
        for invalid in (['walker', '--instruct', ' '], ['walker', '--local-vlm', 'weights'],
                        ['walker', '--navigate-to', 'box', '--vlm-device', 'cuda:0'],
                        ['walker', '--instruct', '观察', '--vlm-device', 'cpu'],
                        ['walker', '--instruct', '观察', '--local-vlm', '--vlm-device', 'cpu', '--vlm-precision', 'nf4'],
                        ['walker', '--demo', 'decision', '--obstacle', '1', '2', '1', '1', '1']):
            with self.subTest(args=invalid), self.assertRaises(ValueError):
                _validate(parser.parse_args(invalid))
        with self.assertRaises(FileNotFoundError):
            QwenVision(ROOT / 'missing-local-vlm')
        subprocess.run([sys.executable, '-I', '-c', 'import sys\n'
                        'from atlas_harness.adapters.walker import QwenVision\n'
                        'assert not {"torch", "transformers", "mujoco", "bitsandbytes"}.intersection(sys.modules)'],
                       check=True)

    def test_atlas_default_without_silent_fallback(self):
        args = build_parser().parse_args(['walker', '--instruct', '观察厨房'])
        _validate(args)
        self.assertEqual(args.task, FRIDGE)
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, 'BASE_URL'):
            _decision_client(args)
        with patch('atlas_harness.app.vlm_provider.load_vlm_config', return_value={'media_scope': ['demo']}):
            with self.assertRaisesRegex(ValueError, 'robot RGB'):
                _decision_client(args)
        with patch.dict(os.environ, dict(BASE_URL='https://example.invalid/v1', API_MODEL='test', API_KEY='dummy')):
            self.assertIsInstance(_decision_client(args), ResponsesModelClient)
        args = build_parser().parse_args(['walker', '--demo', 'decision', '--local-vlm'])
        _validate(args)
        with patch('atlas_harness.adapters.walker.QwenVision') as local:
            self.assertIs(_decision_client(args), local.return_value)
            local.assert_called_once_with(args.local_vlm, device='cuda:0', four_bit=True)

    def test_responses_stream_contains_only_task_observations_and_feedback(self):
        args = build_parser().parse_args(['walker', '--demo', 'decision'])
        _validate(args)

        def stream(decision):
            text = {'type': 'output_text', 'text': json.dumps(decision)}
            output = [{'type': 'message', 'content': [text]}]
            event = {'type': 'response.completed', 'response': {'status': 'completed', 'output': output}}
            response = BytesIO(f'data: {json.dumps(event)}\n\ndata: [DONE]\n\n'.encode())
            response.headers = Message()
            response.headers['Content-Type'] = 'text/event-stream'
            return response

        env = dict(BASE_URL='https://example.invalid/v1', API_MODEL='fixture', API_KEY='test-only')
        with patch.dict(os.environ, env, clear=True), patch('urllib.request.build_opener') as build:
            send = build.return_value.open
            send.side_effect = [stream(HAND), stream(DONE)]
            result = run_task(self.walker, args.instruct, client=_decision_client(args), standoff=.9,
                              speed=.22, timeout=15., cancel=None, on_step=None)
        self.assertEqual(result['status'], 'success')
        self.assertEqual(send.call_count, 2)
        for i, call in enumerate(send.call_args_list):
            request, = call.args
            self.assertEqual(request.full_url, 'https://example.invalid/v1/responses')
            payload = json.loads(request.data)
            self.assertEqual(payload['model'], 'fixture')
            self.assertTrue(payload['stream'])
            self.assertFalse(payload['tools'])
            text, image = payload['input'][1]['content']
            context = json.loads(text['text'])
            self.assertEqual(context['task'], args.instruct)
            self.assertEqual(context['history'], result['steps'][:i])
            self.assertNotIn('locomanilab', text['text'])
            self.assertNotIn('geometry_success', text['text'])
            self.assertEqual(image['type'], 'input_image')
            self.assertTrue(image['image_url'].startswith('data:image/png;base64,'))

    @unittest.skipUnless(WALKER_URDF.is_file() and MODEL.is_file(), 'requires Walker and ONNX assets')
    def test_scene13_camera_and_hand_with_scripted_model(self):
        from tienkung_velocity import VelocityController
        pro = WalkerModel(WALKER_URDF)
        sim = Scene13Simulation(ROOT, FRIDGE, pro)
        self.addCleanup(sim.close)
        walker = Walker(SimExecution(sim), WalkerController(VelocityController(str(MODEL))), pro)
        start = walker.begin_episode()
        for task, options in [('', {}), ('看左边', {'speed': 0.}), ('找箱子', {'standoff': np.nan})]:
            with self.assertRaises(ValueError):
                walker.run_task(task, client=self.client, **options)
        self.assertIs(walker.state(), start)
        self.client.complete.side_effect = [ModelResponse(content=x) for x in [LOOK, HAND, DONE]]
        args = build_parser().parse_args(['walker', '--instruct', '看左边，握紧左手'])
        _validate(args)
        stdout = StringIO()
        with redirect_stdout(stdout):
            _run_walker(args, walker, sim, client=self.client)
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([r['phase'] for r in rows], ['action', 'action', 'decision'])
        result = rows[-1]
        self.assertEqual(result['status'], 'success')
        self.assertEqual(result['scene_evaluation'], {'status': 'complete', 'geometry_success': False})
        for call in self.client.complete.call_args_list:
            self.assertNotIn('scene_evaluation', call.args[0][1]['content'][0]['text'])
        self.assertFalse(result['navigation_verified'])
        self.assertTrue(result['standing'])
        self.assertEqual(walker.head_target, (1.05, 0., 0.))
        self.assertGreater(max(result['steps'][1]['feedback']['joint_positions']['left'].values()), .9)
        self.assertGreater(result['steps'][1]['frame_id'], result['steps'][0]['frame_id'])


if __name__ == '__main__':
    unittest.main()
