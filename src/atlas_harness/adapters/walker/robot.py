"""Synchronous Walker simulation tools. A single driver owns the complete 50 Hz stream."""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real

import numpy as np

from atlas_harness.core.geometry import quaternion_conjugate, quaternion_rotate
from ..tienkung.controller import CONTROL_DT, LITE_JOINTS, PRO_BODY_JOINTS, PRO_JOINTS, _check_names, _vector
from ..tienkung.kinematics import ARMS, ProKinematics, tcp_pose
from ..tienkung.motion import ArmPath, ArmTarget, Reference, smooth, track
from .navigation import GaitFeedback, pose, stop_reference, world_goal, wrap

ZERO = (0., 0., 0.)
HEAD = ('head_yaw_joint', 'head_pitch_joint', 'head_roll_joint')
WAIST = 'body_yaw_joint'


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and -math.inf < value < math.inf


def _sides(arm):
    if arm == 'both':
        return tuple(ARMS)
    if arm not in ARMS:
        raise ValueError('expected left, right or both')
    return (arm,)


def _blend(start, end, t):
    return {n: start[n] + (v - start[n]) * t for n, v in end.items()}


class Walker:
    """One instance per simulation. The velocity backend must report its actual mode."""

    def __init__(self, execution, controller, pro, *, on_tick=None, detector=None):
        self.execution, self.controller, self.pro = execution, controller, pro
        self.detector = detector
        self.kin = ProKinematics(pro)
        self.on_tick = on_tick
        self._episode = 0
        self._fault = True

    def begin_episode(self):
        self._fault = True
        state = self.execution.begin_episode()
        _check_names(state.joint_names, PRO_JOINTS, 'Pro feedback')
        self.controller.reset()
        self._episode += 1
        self._quiet = 0
        self._refs = {}
        self._arm_guard = None
        self.interruption = {}
        self._balance_arms = set()
        self._ankle_bias = 0.
        self._initial = dict(zip(state.joint_names, state.joint_position, strict=True))
        self._upper = {n: self._initial[n] for n in PRO_BODY_JOINTS if n not in LITE_JOINTS}
        self._hands = {arm: self.pro.hand_targets(arm, {n: self._initial[n] for n in names})
                       for arm, names in self.pro.active_hands.items()}
        self._fault = False
        for _ in range(round(2. / CONTROL_DT)):
            self._tick()
        if not self.standing:
            self.stop()
        return self.state()

    def state(self):
        return self.execution.read_state()

    @property
    def mode(self):
        return self.controller.backend.mode

    @property
    def standing(self):
        return not self._fault and self._quiet >= round(.3 / CONTROL_DT)

    @property
    def controlled_arms(self):
        return tuple(self._refs)

    @property
    def arm_return_errors(self):
        """Largest measured joint error (rad) on each arm released to the gait."""
        state = self.state()
        measured = dict(zip(state.joint_names, state.joint_position, strict=True))
        return {side: max(abs(float(measured[n]) - self._last[n]) for n in names)
                for side, names in ARMS.items() if side not in self._refs}

    @property
    def arms_home(self):
        # Releasing a reference does not imply the physical arm followed it.
        # Allow for gravity sag at rest, but not a wrist caught on furniture.
        return not self._refs and all(error <= .12 for error in self.arm_return_errors.values())

    def _require_standing(self):
        if not self.standing:
            raise RuntimeError('requires sustained measured standing')

    def _balance(self, state, walk):
        """Compensate for extended Pro arms during stationary manipulation only."""
        if self.mode != 'standing':
            self._ankle_bias = 0.
            return walk
        # The Lite controller estimates load with nominal arms. Reserve pitch
        # authority before contact using measured forward wrist extension (m).
        yaw = pose(state)[2]
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.])
        extension = sum(max(0., (tcp_pose(state, side)[0] - state.root_position_w) @ forward - .10)
                        for side in self._balance_arms)
        # Simulation calibration: 1 rad/m, capped at .31 rad, ramp at .5 rad/s
        # including on return. Leave the backend state and drive gains intact.
        target = min(.31, extension)
        self._ankle_bias += float(np.clip(target - self._ankle_bias, -.01, .01))
        legs = dict(walk.legs)
        for joint in ('ankle_pitch_l_joint', 'ankle_pitch_r_joint'):
            lo, hi, _ = self.pro.limits[joint]
            legs[joint] = float(np.clip(legs[joint] + self._ankle_bias, lo, hi))
        return type(walk)(legs, walk.swing, walk.is_pro)

    def _tick(self, velocity=ZERO):
        if self._fault:
            raise RuntimeError('begin a new episode after a control fault')
        self._fault = True  # A partial step cannot be retried with the same backend history.
        state = self.state()
        if self._refs:
            self.kin.sync(state)
            for side, ref in self._refs.items():
                angles = track(self.kin, side, ref)
                for n, q in zip(ARMS[side], angles, strict=True):
                    prev = self._last[n]
                    step = self.pro.velocities[n] * CONTROL_DT
                    self._upper[n] = float(np.clip(q, prev - step, prev + step))
        walk = self.controller.step(state, velocity)
        if self._balance_arms or self._ankle_bias:
            walk = self._balance(state, walk)
        self._swing = walk.swing
        command = walk.compose(upper_body=self._upper, hands=self._hands)
        self.execution.send_command(command)
        self._last = command.body_targets
        state = self.state()
        if state.fell or state.root_position_w[2] < .8:
            raise RuntimeError(f'walker fell at {state.sim_time_s:.2f} s')
        velocity_w = _vector(state.root_linear_velocity_w, 3, 'measured root velocity')
        quiet = (self.mode == 'standing' and np.linalg.norm(velocity_w) < .025
                 and np.linalg.norm(state.root_angular_velocity_body) < .06
                 and np.linalg.norm(state.root_quaternion_wxyz[1:3]) < math.sin(.08 / 2))
        self._quiet = self._quiet + 1 if quiet else 0
        if self.on_tick is not None:
            self.on_tick(state)
        if self._arm_guard is not None:
            self._arm_guard.observe(state)
        self._fault = False

    def wait(self, n):
        """Hold the current references for n controller ticks (20 ms each)."""
        if type(n) is not int or n < 0:
            raise ValueError('expected a nonnegative tick count')
        for _ in range(n):
            self._tick()
        return self.state()

    def stop(self):
        modes = [self.mode]
        for i in range(round(8. / CONTROL_DT)):
            self._tick()
            if self.mode != modes[-1]:
                modes.append(self.mode)
            if self.standing:
                return dict(modes=modes, brake_s=(i+1)*CONTROL_DT)
        self._fault = True
        raise RuntimeError('zero command did not produce sustained standing in 8 s')

    def _require_travel(self):
        self._require_standing()
        if self._refs or self._upper[WAIST] != self._initial[WAIST]:
            raise RuntimeError('return arms and waist with home() before walking')

    def move(self, vx=0., vy=0., wz=0., *, duration, head=None, grips=None):
        """Timed body velocity, followed by braking. Pure forward travel tracks measured progress."""
        velocity = (vx, vy, wz)
        if (not all(map(_number, (*velocity, duration))) or duration < .3
                or not math.isfinite(duration / CONTROL_DT)
                or not math.isclose(round(duration/CONTROL_DT)*CONTROL_DT, duration, rel_tol=0., abs_tol=1e-10)
                or max(map(abs, velocity)) < .05 or np.any(np.abs(velocity) > [.30, .15, .30])):
            raise ValueError('expected bounded body velocities and at least 0.3 s in 20 ms increments')
        forward = vx > 0. and vy == wz == 0.
        if not forward and duration > 3.:
            raise ValueError('only straight forward travel supports durations over 3 s')
        self._require_travel()
        ticks = round(duration / CONTROL_DT)
        apply = self._ramp(self._posture(head, None), self._grips(grips), ticks)
        feedback = GaitFeedback(pose(self.state())) if forward else None
        return self._walk(ticks, velocity, feedback, apply=apply)

    def dock(self, target=None, *, by=None, speed=.24, position_tol=.02, yaw_tol=.02, timeout=36.):
        """Park the pelvis at world (x, y, yaw) or by a start-frame displacement.

        The timeout bounds pursuit in simulation seconds. Braking and wrist
        recovery always follow. Errors use the actual final standing pose.
        """
        return self._go_to_pose(target, by, speed, position_tol, yaw_tol, timeout, navigate=False)

    def navigate(self, target=None, *, by=None, speed=.22, position_tol=.02, yaw_tol=.02, timeout=90.):
        """Follow observed level ground around static obstacles, then dock at world target or relative by.

        The timeout covers locomotion. Head scanning, braking and stance recovery
        are separate. Inspect reached and reason before starting manipulation.
        """
        return self._go_to_pose(target, by, speed, position_tol, yaw_tol, timeout, navigate=True)

    def adjust_stance(self, xy, *, speed=.22, timeout=36.):
        """Guard a small body-relative translation with a local depth survey."""
        from .stance import StanceGuard
        offset = _vector(xy, 2, 'stance correction')
        if not .04 <= np.linalg.norm(offset) <= StanceGuard.max_shift:
            raise ValueError('expected a stance shift of 0.04 to 0.34 m')
        return self._go_to_pose(None, (*offset, 0.), speed, .02, .02, timeout,
                                navigate=True, guard=StanceGuard)

    def navigate_to(self, instruction, *, standoff=.90, speed=.22, timeout=90.):
        """Approach a visible landmark using the configured RGB phrase detector, then verify it."""
        from .language import navigate_to
        self._require_landmark_travel(standoff, speed, timeout)
        return navigate_to(self, instruction, standoff=standoff, speed=speed, timeout=timeout)

    def run_task(self, instruction, *, client, standoff=.90, speed=.22, timeout=90., cancel=None, on_step=None):
        """Decide from head RGB and action feedback at standing boundaries. Timeout is per navigation."""
        from .decision import run_task
        self._require_landmark_travel(standoff, speed, timeout)
        return run_task(self, instruction, client=client, standoff=standoff, speed=speed, timeout=timeout,
                        cancel=cancel, on_step=on_step)

    def _require_landmark_travel(self, standoff, speed, timeout):
        self._validate_travel(speed, timeout)
        if not _number(standoff) or not .70 <= standoff <= 5.:
            raise ValueError('expected landmark standoff of 0.70 to 5 metres')
        self._require_travel()

    @property
    def head_target(self):
        """Current commanded head yaw, pitch and roll, in radians."""
        return tuple(self._upper[n] for n in HEAD)

    @staticmethod
    def _validate_travel(speed, timeout):
        if (not _number(speed) or not .05 <= speed <= .30 or not _number(timeout)
                or timeout < CONTROL_DT or not math.isfinite(timeout / CONTROL_DT)):
            raise ValueError('expected cruise speed 0.05–0.30 and at least 20 ms timeout')

    def _go_to_pose(self, target, by, speed, position_tol, yaw_tol, timeout, *, navigate, guard=None):
        if (target is None) == (by is None):
            raise ValueError('choose exactly one world target or relative by')
        goal = _vector(target if by is None else by, 3, 'dock pose').copy()
        self._validate_travel(speed, timeout)
        if not _number(position_tol) or not _number(yaw_tol) or position_tol <= 0 or not 0 < yaw_tol <= math.pi:
            raise ValueError('expected positive position and heading tolerances up to pi radians')
        self._require_travel()
        start = pose(self.state())
        if by is not None:
            goal = world_goal(start, goal)
        goal[2] = wrap(goal[2])

        def measure(actual):
            distance = float(np.linalg.norm(goal[:2] - actual[:2]))
            angle = abs(float(wrap(goal[2] - actual[2])))
            return dict(target_w=goal.tolist(), pose_w=actual.tolist(), position_error_m=distance,
                        yaw_error_rad=angle, reached=distance <= position_tol and angle <= yaw_tol)

        initial = measure(start)
        result = dict(modes=[self.mode], duration=0., brake_s=0., decel_s=0., elapsed_s=0.,
                      brake_delta_w=list(ZERO), brake_distance_m=0., standing=True, timed_out=False, delta_w=list(ZERO))
        if initial['reached']:
            if navigate:
                result.update(depth_frames=0, plans=0, detour=False, reason='already_there')
            return {**result, **initial}
        origin = self.state()
        route = None
        if navigate:
            from .routing import DepthRoute
            route = (guard or DepthRoute)(origin, goal)
            head = {name: self._upper[name] for name in HEAD}
            route.scan(self)
        if route is None or route.reason is None:
            feedback = GaitFeedback(stop_reference(goal))
            result = self._walk(math.floor(timeout / CONTROL_DT), (speed, 0., 0.), feedback, docking=True, route=route)
        if route is not None:
            if any(self._upper[name] != value for name, value in head.items()):
                self._transition(head, {})
            result.update(route.report(), elapsed_s=round(self.state().sim_time_s - origin.sim_time_s, 6),
                          delta_w=(self.state().root_position_w - origin.root_position_w).tolist(), standing=self.standing)
        result.update(measure(pose(self.state())))
        if navigate:
            if result['timed_out']:
                result['reason'] = 'timeout'
            if result['reason'] is not None:
                result['reached'] = False  # Do not hand off after a cancelled approach, even if braking ended near goal.
            else:
                result['reason'] = 'arrived' if result['reached'] else 'outside_tolerance'
        return result

    def _walk(self, ticks, velocity, feedback, *, apply=None, docking=False, route=None):
        start = self.state()
        # Leave the eight shoulder/elbow axes to the gait. Keep thumbs clear of the thighs.
        travel = {'wrist_roll_l_joint': .35, 'wrist_roll_r_joint': -.35}
        if velocity[0] > 0.:
            pitch = .35 if feedback else min(4. * velocity[0], 1.)
            travel.update(wrist_pitch_l_joint=pitch, wrist_pitch_r_joint=pitch)
        self._transition(travel, {})
        modes = [self.mode]

        def send(command):
            self._tick(command)
            if self.mode != modes[-1]:
                modes.append(self.mode)

        tick = 0
        while tick < ticks:
            command = velocity
            if route is not None:
                route.update(self, tick)
                if route.reason:
                    break
            if feedback is not None:
                feedback.observe(self.state(), self.mode)
                if route is not None and not route.docking:
                    feedback.previous_ready = False
                    command = route.steer(self.state(), feedback, velocity[0])
                elif docking:
                    if feedback.aligned():
                        break
                    command = feedback.approach(tick, velocity[0])
                else:
                    command = feedback.cruise(tick, velocity[0])
            if apply is not None:
                apply(tick + 1)
            send(command)
            tick += 1

        timed_out = docking and tick == ticks
        brake_start = self.state().root_position_w.copy()
        decel = 0
        abandon = timed_out or (route is not None and route.reason is not None)
        if feedback is not None and (not docking or abandon):
            while decel < round(8. / CONTROL_DT):
                feedback.observe(self.state(), self.mode)
                command = feedback.decelerate(timeout=abandon)
                if command is None:
                    break
                send(command)
                decel += 1
        result = self.stop()
        brake_delta = self.state().root_position_w - brake_start
        self._transition({n: self._initial[n] for n in travel}, {})
        if tick and 'walking' not in modes:
            raise RuntimeError('backend never reported walking')
        end = self.state()
        return dict(modes=modes + result['modes'][1:], brake_s=round(result['brake_s'] + decel * CONTROL_DT, 6),
                    brake_delta_w=brake_delta.tolist(), brake_distance_m=float(np.linalg.norm(brake_delta[:2])),
                    decel_s=decel * CONTROL_DT, duration=round(tick * CONTROL_DT, 6), timed_out=timed_out,
                    elapsed_s=round(end.sim_time_s - start.sim_time_s, 6), standing=self.standing,
                    delta_w=(end.root_position_w - start.root_position_w).tolist())

    def _posture(self, head, waist):
        goals = {}
        if head is not None:
            goals.update(zip(HEAD, _vector(head, 3, 'head yaw, pitch, roll'), strict=True))
        if waist is not None:
            goals[WAIST] = waist
        for name, angle in goals.items():
            lo, hi, _ = self.pro.limits[name]
            if not _number(angle) or not lo <= angle <= hi:
                raise ValueError(f'invalid target for {name}')
        return goals

    def _grips(self, grips):
        hands = {}
        if grips is None:
            return hands
        if not isinstance(grips, Mapping):
            raise ValueError('expected hand commands by side')
        for arm, opening in grips.items():
            if arm not in ARMS:
                raise ValueError('expected left or right hand')
            if isinstance(opening, Mapping):
                hands[arm] = self.pro.hand_targets(arm, opening)
                continue
            if isinstance(opening, str):
                opening = {'open': 1., 'close': 0.}.get(opening)
            if not _number(opening) or not 0. <= opening <= 1.:
                raise ValueError('expected left/right opening of open, close or 0 to 1')
            # Positive URDF flexion. Thumb-2 stays below the chained thumb-3 limit.
            angles = (1. - opening) * np.array([1., .30, 1.15, 1.15, 1.15, 1.15])
            hands[arm] = self.pro.hand_targets(arm, dict(zip(self.pro.active_hands[arm], angles, strict=True)))
        return hands

    def _ticks(self, upper, hands, seconds=.4):
        for start, end in [(self._last, upper), *((self._hands[s], v) for s, v in hands.items())]:
            for name, value in end.items():
                rate = min(self.pro.velocities[name], 1.25)
                seconds = max(seconds, 1.875 * abs(value - start[name]) / rate)
        return math.ceil(seconds / CONTROL_DT)

    def _ramp(self, upper, hands, ticks):
        if ticks < self._ticks(upper, hands, 0.):
            raise ValueError('motion too short for upper-body velocity limits')
        before = dict(self._last)
        initial = dict(self._hands)

        def apply(i):
            u = smooth(i / ticks)
            self._upper.update(upper if i == ticks else _blend(before, upper, u))
            for arm, end in hands.items():
                self._hands[arm] = end if i == ticks else _blend(initial[arm], end, u)
        return apply

    def _transition(self, upper, hands, *, returning=None):
        ticks = self._ticks(upper, hands)
        self._execute_motion(self._ramp(upper, hands, ticks), ticks, 15, returning=returning)

    def _execute_motion(self, apply, ticks, settle, *, returning=None):
        self.interruption = {}
        guard = self._arm_guard
        if guard is not None:
            guard.begin_motion(self.state())
        for i in range(1, ticks + settle + 1):
            if i <= ticks:
                apply(i)
            self._tick()
            if guard is None:
                continue
            if guard.warning:
                self.interruption = dict(interrupted='clearance_limit', **guard.warning)
            elif returning:
                if self._return_unstable():
                    self.interruption = dict(interrupted='tilt_limit')
            else:
                reason = self._reach_limit()
                if reason:
                    self.interruption = dict(interrupted=reason)
            if self.interruption:
                # A hand can catch during return. Keep ownership of all loaded
                # arms so the next action can unload them before walking.
                if returning:
                    self._refs.update(returning)
                    self._balance_arms.update(returning)
                self._hold_measured()
                self.wait(30)
                break
        if not self.standing:
            self.stop()

    def posture(self, *, head=None, waist=None):
        self._require_standing()
        if self._refs and waist is not None:
            raise RuntimeError('return arms before turning the waist')
        self._transition(self._posture(head, waist), {})
        return self.state()

    def gripper(self, arm, opening):
        return self.hands({side: opening for side in _sides(arm)})

    def hands(self, openings):
        self._require_standing()
        self._transition({}, self._grips(openings))
        feedback = dict(zip(self.state().joint_names, self.state().joint_position, strict=True))
        return {arm: {name: float(feedback[name]) for name in self._hands[arm]} for arm in openings}

    def goto(self, arm, xyz=None, *, by=None, quat=None, offset=(0., 0., 0.), grip=None,
             path='auto', dry_run=False, gentle=False):
        if xyz is not None and by is not None:
            raise ValueError('choose xyz or by')
        if xyz is None:
            start, _ = tcp_pose(self.state(), arm, offset)
            xyz = start + _vector(ZERO if by is None else by, 3, 'world displacement')
        result = self.reach({arm: ArmTarget(xyz, quat, offset)}, path=path, dry_run=dry_run,
                            gentle=gentle, grips={} if grip is None else {arm: grip})
        return result[arm]

    def reach(self, targets, *, grips=None, path='auto', dry_run=False, gentle=False):
        """Plan one or both arms before taking ownership. A dry run checks IK only."""
        paths, hands, ticks = self._plan_reach(targets, grips, path, gentle)
        if dry_run:
            return {s: dict(reachable=True, motion_ticks=ticks) for s in paths}
        return self._follow_reach(paths, hands, ticks)

    def _plan_reach(self, targets, grips, path, gentle):
        self._require_standing()
        if not targets or not set(targets) <= set(ARMS):
            raise ValueError('expected at least one left/right arm target')
        start = self.state()
        hands = self._grips(grips)
        paths = {s: ArmPath(self.kin, start, s, goal, path, gentle) for s, goal in targets.items()}
        ticks = self._ticks({}, hands, max(p.seconds for p in paths.values()))
        return paths, hands, ticks

    def _reach_limit(self):
        state = self.state()
        if np.linalg.norm(state.root_quaternion_wxyz[1:3]) > math.sin(.045 / 2):
            return 'tilt_limit'
        # With the ankles near saturation, waiting for the absolute tilt limit
        # can leave insufficient braking authority. Project forward by 8 ticks.
        down = quaternion_rotate(quaternion_conjugate(state.root_quaternion_wxyz), [0., 0., -1.])
        rate = state.root_angular_velocity_body[1]
        predicted = down[0] + 8 * CONTROL_DT * rate
        if rate < -.06 and predicted < -.045:
            return 'tilt_limit'
        if max(down[0], predicted) > .032 and any(self._last[n] >= self.pro.limits[n][1] - .04
                                  for n in ('ankle_pitch_l_joint', 'ankle_pitch_r_joint')):
            return 'tilt_limit'
        for side, ref in self._refs.items():
            point, _ = tcp_pose(state, side, ref.offset)
            if np.linalg.norm(point - ref.xyz) > .105:
                return 'tracking_limit'
        return None

    def _hold_measured(self):
        # Halt both arms together. Keep the current finger ramp values and
        # release accumulated servo error without touching physical state.
        state = self.state()
        self.kin.sync(state)
        for side, ref in self._refs.items():
            point, quat = tcp_pose(state, side, ref.offset)
            self._refs[side] = Reference(self.kin.angles(side).copy(), point, quat, ref.offset, np.zeros(7))

    def _follow_reach(self, paths, hands, ticks, *, guard=None):
        self._require_standing()
        start = self.state()
        ramp = self._ramp({}, hands, ticks)
        if guard is not None:
            self._arm_guard = guard
        if self._arm_guard is not None:
            self._balance_arms.update(paths)

        def apply(i):
            ramp(i)
            self.kin.sync(start)
            for s, p in paths.items():
                self._refs[s] = p.reference(self.kin, i/ticks, ticks*CONTROL_DT)

        self._execute_motion(apply, ticks, 30)
        result = {s: p.result(self.state()) for s, p in paths.items()}
        if self.interruption:
            for item in result.values():
                item.update(self.interruption, reached=False)
        return result

    def _return_unstable(self):
        state = self.state()
        down = quaternion_rotate(quaternion_conjugate(state.root_quaternion_wxyz), [0., 0., -1.])
        pitch_rate = state.root_angular_velocity_body[1]
        # Allow the normal lean of a laterally extended arm. Stop before a
        # growing sagittal disturbance exhausts the available ankle torque.
        return abs(down[0] + 6 * CONTROL_DT * pitch_rate) > .05

    def _home_targets(self, arm):
        upper = {n: self._swing.get(n, self._initial[n]) for side in _sides(arm)
                 if side in self._refs for n in ARMS[side]}
        if arm == 'both':
            upper.update({n: self._initial[n] for n in (*HEAD, WAIST)})
        return upper

    def home(self, arm='both'):
        """Blend to the backend's standing targets, then relinquish swing. Preserve hand commands."""
        self._require_standing()
        upper = self._home_targets(arm)
        returning = {s: self._refs[s] for s in _sides(arm) if s in self._balance_arms}
        for side in _sides(arm):
            self._refs.pop(side, None)
            self._balance_arms.discard(side)
        self._transition(upper, {}, returning=returning)
        if not self._balance_arms:
            self._arm_guard = None
        if returning.keys() & self._refs.keys():
            return self.state()
        for n in upper.keys() & self._swing.keys():
            del self._upper[n]
        return self.state()

    def look(self, cam='head'):
        if cam != 'head':
            raise ValueError('only the head RGB-D camera is available')
        return self.execution.latest_capture(episode_id=self._episode, spec_version=1).frame

    def image(self, cam='head'):
        return self.look(cam).rgb

    def camera(self, cam='head'):
        frame = self.look(cam)
        return frame.intrinsic, frame.camera_position, frame.camera_quaternion_wxyz

    def to_world(self, cam, xy):
        frame = self.look(cam)
        x, y = _vector(xy, 2, 'pixel')
        h, w = frame.depth.shape
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError('pixel outside image')
        depth = float(frame.depth[int(y), int(x)])
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError('missing pixel depth')
        ray = np.linalg.solve(frame.intrinsic, [x, y, 1.])
        return frame.camera_position + quaternion_rotate(frame.camera_quaternion_wxyz, ray * depth)

    def to_pixel(self, xyz, cam='head'):
        k, origin, rotation = self.camera(cam)
        pixel = k @ quaternion_rotate(quaternion_conjugate(rotation), _vector(xyz, 3, 'world point') - origin)
        if pixel[2] <= 0:
            raise ValueError('world point behind camera')
        return pixel[:2] / pixel[2]
