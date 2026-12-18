"""Walker Pro simulation in the Scene13 kitchen or on flat ground."""
from __future__ import annotations

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / 'third_party/TienKung-Lab'
WALKER_MODEL = LAB / 'deploy/tienkung_velocity/walk.onnx'
WALKER_URDF = (ROOT / 'third_party/tiangong2pro_tf/src/tiangong2pro_urdf'
               / 'urdf/tiangong2.0_pro_with_hands.urdf')
PRO_URDF = WALKER_URDF
WALKER_DETECTOR = ROOT / 'models/grounding-dino-tiny'
WALKER_VLM = ROOT / 'models/qwen'
DRAWER = 'locomanilab_open_drawer_scene13'
FRIDGE = 'locomanilab_open_fridge_scene13'
OVEN = 'locomanilab_open_oven_scene13'
_OPEN_GOALS = {
    DRAWER: '完全打开初始站位正前方的厨房抽屉',
    FRIDGE: '打开正前方冰箱已微开的主门',
    OVEN: '完全打开正前方的烤箱门',
}


def configure(parser):
    parser.set_defaults(robot='walker')
    parser.add_argument('--urdf', '--pro-urdf', type=Path, help='Walker URDF with sibling meshes directory')
    parser.add_argument('--task', choices=('flat', *_OPEN_GOALS), help='flat ground or a Scene13 kitchen task')
    parser.add_argument('--lab', type=Path, help='alternate TienKung-Lab with a built deploy/install tree')
    parser.add_argument('--model', type=Path, help='override the included walk.onnx')
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument('--demo', choices=('drawer', 'navigation', 'language', 'decision', 'manipulation'),
                        help='decision and manipulation send head RGB to the configured ATLAS model by default')
    motion.add_argument('--instruct', metavar='TASK', help='send task, head RGB and action feedback to the configured ATLAS model')
    parser.add_argument('--local-vlm', type=Path, nargs='?', const=WALKER_VLM, metavar='DIR',
                        help='explicitly use an offline Qwen3.5 checkpoint for decisions')
    parser.add_argument('--vlm-device', help='VLM inference device (default cuda:0)')
    parser.add_argument('--vlm-precision', choices=('nf4', 'native'), help='default NF4 on CUDA, float32 on CPU')
    motion.add_argument('--navigate-to', metavar='INSTRUCTION', help='approach a visible landmark by description')
    parser.add_argument('--detector', type=Path, help='local Grounding DINO checkpoint directory')
    parser.add_argument('--detector-device', help='phrase detector device, e.g. cpu (default) or cuda:0')
    parser.add_argument('--standoff', type=float, help='horizontal distance to the observed surface (default 0.90 m)')
    motion.add_argument('--navigate', type=float, nargs=3, metavar=('DX', 'DY', 'DYAW'),
                        help='navigate on observed ground to a start-relative pose')
    motion.add_argument('--navigate-world', type=float, nargs=3, metavar=('X', 'Y', 'YAW'),
                        help='navigate around static obstacles to a world pose')
    parser.add_argument('--obstacle', type=float, nargs=5, action='append', metavar=('X', 'Y', 'SX', 'SY', 'SZ'),
                        help='add a solid box to flat simulation, world centre XY and full sizes in metres, repeatable')
    motion.add_argument('--velocity', type=float, nargs=3, metavar=('VX', 'VY', 'WZ'))
    motion.add_argument('--dock', type=float, nargs=3, metavar=('DX', 'DY', 'DYAW'),
                        help='relative to the measured starting heading, metres and radians')
    motion.add_argument('--dock-world', type=float, nargs=3, metavar=('X', 'Y', 'YAW'),
                        help='world pelvis target, metres and radians')
    parser.add_argument('--speed', type=float, help='forward cruise m/s (navigation 0.22, docking 0.24)')
    parser.add_argument('--timeout', type=float, help='pursuit seconds before braking (navigation 90, docking 36)')
    parser.add_argument('--seconds', type=float, help='velocity command duration in seconds (default 2)')
    parser.add_argument('--zero-seconds', type=float, help='additional standing time after braking')
    parser.add_argument('--viewer', action='store_true', help='display the simulation window')
    parser.add_argument('--capture-dir', type=Path, help='new directory for the final on-board RGB image, depth and calibration')
    parser.set_defaults(func=run)


def _save_capture(directory, image):
    import numpy as np
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=False)
    Image.fromarray(image.rgb).save(directory / 'rgb.png')
    np.savez_compressed(directory / 'depth.npz', depth_m=image.distance_to_image_plane,
                        K=image.intrinsic_matrix, position_w=image.camera_position_w,
                        quaternion_ros_wxyz=image.camera_quaternion_ros_wxyz, sim_time_s=image.sim_time_s)


def _validate(args):
    from atlas_harness.adapters.walker import CONTROL_DT

    if args.demo == 'decision':
        args.instruct = ('观察正前方最近的厨房设施，不要走动。如果是冰箱就合上左手，如果是烤箱就合上右手。'
                         '如果都不是或无法确定，请保持原位并报告。')
    if args.demo in ('drawer', 'manipulation'):
        if args.task is None:
            args.task = DRAWER
        tasks = (DRAWER,) if args.demo == 'drawer' else tuple(_OPEN_GOALS)
        if args.task not in tasks:
            raise ValueError(f'--demo {args.demo} requires Walker and one of {tasks}')
        if args.demo == 'manipulation':
            args.instruct = _OPEN_GOALS[args.task] + '，然后脱离把手、收回双臂并站稳。'
    elif args.task is None:
        args.task = FRIDGE if args.instruct is not None else 'flat'
    if args.demo in ('navigation', 'language'):
        if args.task != 'flat' or args.obstacle:
            raise ValueError('the navigation demo supplies its own flat scene and obstacles')
        if args.demo == 'language':
            args.obstacle = [(1.75, -.12, .50, .60, .66), (4.6, .35, .60, .84, 1.24)]
            args.navigate_to = '走到最远的橙色箱子前面'
        else:
            args.obstacle = [(1.85, 0., .52, .70, 1.)]
            args.navigate = (4., 0., 0.)
    if args.obstacle and args.task != 'flat':
        raise ValueError('--obstacle is available in flat simulation only')
    if args.instruct is not None:
        if not args.instruct.strip():
            raise ValueError('expected a nonempty Walker task')
        if args.local_vlm is None and (args.vlm_device is not None or args.vlm_precision is not None):
            raise ValueError('device and precision options for the VLM require --local-vlm')
        if args.vlm_device == 'cpu' and args.vlm_precision == 'nf4':
            raise ValueError('NF4 inference requires CUDA')
    elif any(v is not None for v in (args.local_vlm, args.vlm_device, args.vlm_precision)):
        raise ValueError('VLM options require --instruct, --demo decision or --demo manipulation')
    if args.navigate_to is not None:
        from atlas_harness.adapters.walker.language import parse_instruction
        parse_instruction(args.navigate_to)
    elif args.instruct is None and any(v is not None for v in (args.detector, args.detector_device, args.standoff)):
        raise ValueError('detector and standoff options require language navigation or a VLM task')
    positioning = any(v is not None for v in (args.dock, args.dock_world, args.navigate, args.navigate_world,
                                              args.navigate_to, args.instruct))
    if (args.demo or positioning) and (args.seconds is not None or args.zero_seconds is not None):
        raise ValueError('--seconds and --zero-seconds apply only to velocity commands')
    if not positioning and (args.speed is not None or args.timeout is not None):
        raise ValueError('--speed and --timeout require docking or navigation')
    if args.capture_dir and args.capture_dir.exists():
        raise FileExistsError(f'choose a new capture directory: {args.capture_dir}')
    args.velocity = args.velocity or (0., 0., 0.)
    args.seconds = 2. if args.seconds is None else args.seconds
    if args.zero_seconds is None:
        args.zero_seconds = 0.
    if not all(map(math.isfinite, args.velocity)):
        raise ValueError('expected finite body velocities')
    for duration in (args.seconds, args.zero_seconds):
        if (not math.isfinite(duration / CONTROL_DT) or duration < 0 or
                not math.isclose(round(duration / CONTROL_DT) * CONTROL_DT, duration, rel_tol=0., abs_tol=1e-10)):
            raise ValueError('durations must be nonnegative multiples of 20 ms')
    if args.seconds < CONTROL_DT:
        raise ValueError('expected at least one command tick')


def _decision_client(args):
    if args.local_vlm is None:
        from .vlm_provider import create_model_client, load_vlm_config
        config = load_vlm_config()
        if 'robot_rgb' not in config.get('media_scope', ()):
            raise ValueError('ATLAS provider does not allow robot RGB')
        return create_model_client(config)
    from atlas_harness.adapters.walker import QwenVision
    device = args.vlm_device or 'cuda:0'
    quantized = (args.vlm_precision or ('native' if device == 'cpu' else 'nf4')) == 'nf4'
    return QwenVision(args.local_vlm, device=device, four_bit=quantized)


def _run_walker(args, walker, sim, *, client=None):
    import numpy as np
    from atlas_harness.adapters.walker import CONTROL_DT
    from atlas_harness.core.geometry import quaternion_yaw

    def report(phase, values):
        print(json.dumps(dict(robot='walker', task=args.task, phase=phase,
                              sim_time_s=round(walker.state().sim_time_s, 6), **values), allow_nan=False), flush=True)

    if args.demo == 'drawer':
        from .walker_drawer import open_drawer
        open_drawer(walker, report)
        score = sim.evaluate_task_geometry()
        report('evaluation', dict(**score, mode=walker.mode, standing=walker.standing))
        if not score['geometry_success']:
            raise RuntimeError('drawer did not meet the opening and hold criteria')
    elif any(v is not None for v in (args.dock, args.dock_world, args.navigate, args.navigate_world,
                                     args.navigate_to, args.instruct)):
        options = {k: v for k, v in [('speed', args.speed), ('timeout', args.timeout),
                                     ('standoff', args.standoff)] if v is not None}
        if args.instruct is not None:
            result = walker.run_task(args.instruct, client=client, on_step=lambda step: report('action', step),
                                     **options)
            # A custom instruction can succeed while the scene's own task is still incomplete.
            # Evaluate only after the last model turn and keep the verdict out of its history.
            evaluate = getattr(sim, 'evaluate_task_geometry', None)
            score = evaluate() if evaluate else None
            report('decision', dict(result, scene_evaluation=score, controlled_arms=list(walker.controlled_arms),
                                    arms_home=walker.arms_home, return_error_rad=walker.arm_return_errors))
            if result['status'] != 'success':
                raise RuntimeError(f"Walker task ended with status {result['status']}")
            if args.demo == 'manipulation':
                if not score or not score['geometry_success']:
                    raise RuntimeError(f'{args.task} did not meet the opening and hold criteria')
                if not walker.arms_home or not walker.standing:
                    raise RuntimeError('Walker did not return both arms and stand still')
            return
        if args.navigate_to is not None:
            result = walker.navigate_to(args.navigate_to, **options)
            report('navigate_to', result)
        elif args.navigate is not None or args.navigate_world is not None:
            result = walker.navigate(args.navigate_world, by=args.navigate, **options)
            report('navigate', result)
        else:
            result = walker.dock(args.dock_world, by=args.dock, **options)
            report('dock', result)
        if not result['reached']:
            if 'reason' in result:
                raise RuntimeError(f"Walker navigation stopped: {result['reason']}")
            raise RuntimeError('Walker stopped outside the requested docking tolerances')
    else:
        start = walker.state()
        if any(args.velocity):
            result = walker.move(*args.velocity, duration=args.seconds)
        else:
            walker.wait(round(args.seconds / CONTROL_DT))
            result = dict(duration=args.seconds, brake_s=0., standing=walker.standing)
        state = walker.wait(round(args.zero_seconds / CONTROL_DT))
        yaw = quaternion_yaw(start.root_quaternion_wxyz)
        delta = state.root_position_w - start.root_position_w
        report('move', dict(**result, command=list(args.velocity), mode=walker.mode,
                            forward_m=float(delta[0]*np.cos(yaw) + delta[1]*np.sin(yaw)),
                            end_speed_xy_m_s=float(np.linalg.norm(state.root_linear_velocity_w[:2]))))
        if not walker.standing:
            raise RuntimeError('Walker did not maintain standing')


def run(args):
    from atlas_harness.adapters.sim_execution import SimExecution
    from atlas_harness.adapters.walker import CONTROL_DT, WalkerController
    from atlas_harness.core.geometry import quaternion_yaw

    _validate(args)
    client = _decision_client(args) if args.instruct is not None else None
    model = args.model or (args.lab.expanduser() / 'deploy/install/tienkung_velocity/share/tienkung_velocity/walk.onnx'
                           if args.lab else WALKER_MODEL)
    display = os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')
    if args.viewer and not display:
        raise RuntimeError('the MuJoCo viewer needs a display, omit --viewer for headless execution')
    camera = args.capture_dir or args.demo or args.navigate or args.navigate_world or args.navigate_to or args.instruct
    if camera and not args.viewer and not display:
        os.environ.setdefault('MUJOCO_GL', 'egl')
    detector = None
    # Observation and hand tasks can run with the ATLAS provider alone.
    if args.navigate_to is not None or (args.instruct is not None and
                                        (args.detector or (WALKER_DETECTOR / 'model.safetensors').is_file())):
        from atlas_harness.adapters.walker import GroundingDino
        detector = GroundingDino(args.detector or WALKER_DETECTOR, device=args.detector_device or 'cpu')
    try:
        from tienkung_velocity import VelocityController
    except ImportError as exc:
        raise RuntimeError(f'build the native binding with .venv/bin/python -I tools/prepare.py ({exc})') from exc
    if not model.is_file():
        raise FileNotFoundError(f'missing walk.onnx: {model}')
    controller = WalkerController(VelocityController(str(model)))
    urdf = args.urdf or WALKER_URDF
    with ExitStack() as stack:
        if args.task == 'flat':
            from atlas_harness.adapters.walker import WalkerSimulation
            sim = WalkerSimulation(urdf, obstacles=args.obstacle or ())
            description = sim.pro
        else:
            from atlas_harness.adapters.tienkung.scene13 import Scene13Simulation
            from atlas_harness.adapters.walker import WalkerModel
            if not (ROOT / 'assets/locomanilab/scene13').is_dir():
                raise FileNotFoundError('run .venv/bin/python -I tools/prepare.py --scene-only first')
            description = WalkerModel(urdf)
            sim = Scene13Simulation(ROOT, args.task, description)
        execution = SimExecution(sim)
        stack.callback(execution.close)
        from atlas_harness.adapters.walker import Walker
        walker = Walker(execution, controller, description, detector=detector)
        state = walker.begin_episode()
        viewer = None
        if args.viewer:
            import mujoco.viewer
            viewer = stack.enter_context(mujoco.viewer.launch_passive(sim.model, sim.data))
            with viewer.lock():
                if hasattr(sim, 'render_options'):
                    sim.render_options.apply(viewer.opt)
                viewer.cam.lookat[:] = state.root_position_w
                viewer.cam.distance = 2.7
                viewer.cam.azimuth = math.degrees(quaternion_yaw(state.root_quaternion_wxyz)) + 40
                viewer.cam.elevation = -20
        last = time.monotonic()

        def show(sample):
            nonlocal last
            if viewer is not None:
                if not viewer.is_running():
                    raise InterruptedError('viewer closed')
                if args.task == 'flat':
                    with viewer.lock():
                        viewer.cam.lookat[:2] = sample.root_position_w[:2]
                viewer.sync()
            time.sleep(max(0., CONTROL_DT - (time.monotonic() - last)))
            last = time.monotonic()

        if args.viewer:
            walker.on_tick = show
        _run_walker(args, walker, sim, client=client)
        if args.capture_dir:
            image = sim.capture()
            _save_capture(args.capture_dir, image)
