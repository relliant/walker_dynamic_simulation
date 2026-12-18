"""Single-step, body-relative manipulation tools. No simulator or task state."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from ..tienkung.kinematics import ARMS, UnreachablePath, tcp_pose
from ..tienkung.motion import ArmTarget
from .measurement import regions
from .navigation import pose, rotation
from .stance import StanceGuard


PROMPT = """
移动操作工具（仍然每次只输出一个 JSON；以下位置和位移用米，按当前骨盆朝向，依次为前、左、上，负数为后、右、下）：
- 测量当前图像：{"status":"proposal","action":"measure","frame_id":123,"box":[20,30,500,400],"kind":"bar"}。填最后一张图的实际帧号和原图像素矩形 [左,上,右,下]。bar 搜索框内完整的深色短横杆，返回估计轴心。horizontal 或 vertical 按图中方向测任意颜色的横杆或竖杆，可只框想操作的一段，横跨杆的两侧都要留背景，沿杆方向留足长度，返回局部中段可见表面，并非内部轴心。surface 用小框测均匀可见面。自行核对返回框和三维坐标，区别相邻物体和自己的手。空结果可换选区或视角。
- 短步调位：{"status":"proposal","action":"adjust","xy":[-0.1,0.1]}。平移长度 0.04~0.34，不转身。自动扫视地面并检查，拒绝时 alternatives 是实测可行的候选位移，不会自动执行。近障时应远离；调位后旧测量失效，需重新观察。操作时给躯干、手腕和物体运动留空间，别站在运动路径上。移动前必须归还手臂。
- 手臂：{"status":"proposal","action":"reach","targets":{"left":{"ref":"p1","delta":[0,0,0.08],"tool":"hook"}},"path":"auto","preview":true}。targets 可含 left、right 或两者。preview=true 只预检，false 才执行。ref 填测量返回的静态参考编号或 current（该手现在的实测工具点）；delta 是相对它的位移，每次长度不超过 0.30。path=auto 为关节插值，适合空中首次接近；line 为缓慢直线，适合近物小幅调整和接触。一次只到一个点，工具不会自行抓取或拉动。
- tool=tcp 是腕末端原点，保持当前姿态；tool=hook 是手指向下、朝自身弯曲的内侧虚拟勾点，自动采用标定手型（开度 0.70），可对准横杆轴心。hook 有效工作区通常在身前约 0.4~0.5、同侧外方约 0.2~0.3；太近可能撞到自己。勾点已计入手型偏置，对齐轴心时四指末节位于勾点前方约 0.008~0.026，向下最多伸出 0.025，掌根向身体一侧延伸约 0.14。关节插值的途中可能扫到物体。接近、脱离都要给实体手指和手掌留出净空。
- hook 目标可加 "rpy_deg":[滚转,俯仰,偏航]，相对默认手型依次绕身体前、左、上固定轴右手旋转，单位度，绝对值上限依次 90、60、90。每次均为绝对设定，省略则恢复默认。滚转 +90 使原来向下的指尖朝左，-90 朝右，掌根在相反侧。两手都能选，左右腕可达姿态不同。姿态改变时勾点仍在指弯内侧。preview 只验证自身运动学和本体净空。
- 对会旋转的物体，结合前后画面和测量判断实际运动方向、弧线、手腕朝向、后续可达空间及是否需要换站位。at 相对动作结束时的骨盆。travel 是工具点相对地面的实际位移，remaining 是从终点实测工具点到原指令目标的差向量，二者都用动作开始时的前左上轴表示。每段从实测位置重新起步，current 不累加上一段受力未走完的距离。静态点不会随物体移动。lag_mm 是末端跟踪偏差，受力时可以有明显偏差，运动到位也不保证物体移动。
- interrupted 表示实际动作已启动后中止，双臂改为保持。tilt_limit 为失衡趋势，tracking_limit 为跟踪偏差过大，clearance_limit 为本体接近，links 和 gap_mm 给出触发时的连杆和间距。预检中 tight_clearance 表示计划路径包含制动区内的近距离姿态，给出最小间距，继续靠近会中止。预检通过后受力仍会改变实际路径。在靠近身体或低处操作时，考虑前臂、腕和髋部的空间，选择有足够侧向余量的可达接触点。间距不足时可尝试增大间距的动作。用新画面和实测值决定如何调整，必要时可脱离、收臂、调位后重新选点或换手。
- 手指也可用 {"status":"proposal","action":"hand","side":"left","fraction":0.5}，0 全合 1 全开。收臂用 {"status":"proposal","action":"home","side":"both"}，可选 left/right/both，保持手型，both 同时恢复头部。收臂时手臂会沿关节插值扫回身体两侧，先给整条路径留出空间。收臂中止后仍控制该臂，tcp_at 给出当前腕末端位置，可继续用 current 调整。controlled_arms 只表示控制权。arms_home 为真才表示两臂均已收回，return_error_rad 是各归还手臂的最大关节偏差。偏差大时结合新画面检查手是否受阻。执行层只检查运动能力，不保证环境无碰撞。根据反馈、操作前后画面判断进展，失败要调整而非重复。只做任务所需的动作。"""


def _number(value):
    return type(value) in (int, float) and -1e6 < value < 1e6


def _vector(value, n):
    return isinstance(value, list) and len(value) == n and all(map(_number, value))


def _valid_target(t):
    if not isinstance(t, dict) or set(t) - {'rpy_deg'} != {'ref', 'delta', 'tool'}:
        return False
    if 'rpy_deg' in t:
        angles = t['rpy_deg']
        if (t['tool'] != 'hook' or not _vector(angles, 3) or
                any(abs(a) > limit for a, limit in zip(angles, (90, 60, 90), strict=True))):
            return False
    return (isinstance(t['ref'], str) and bool(t['ref']) and t['tool'] in ('tcp', 'hook') and
            _vector(t['delta'], 3) and math.hypot(*t['delta']) <= .30)


def valid_proposal(d):
    action = d.get('action')
    fields = set(d) - {'status', 'action'}
    if action == 'measure':
        return (fields == {'frame_id', 'box', 'kind'} and type(d['frame_id']) is int and d['frame_id'] >= 0
                and d['kind'] in ('bar', 'surface', 'horizontal', 'vertical') and _vector(d['box'], 4)
                and all(type(x) is int for x in d['box']))
    if action == 'adjust':
        return fields == {'xy'} and _vector(d['xy'], 2) and .04 <= math.hypot(*d['xy']) <= StanceGuard.max_shift
    if action == 'home':
        return fields == {'side'} and d['side'] in ('left', 'right', 'both')
    if action == 'hand':
        return (fields == {'side', 'fraction'} and d['side'] in ('left', 'right', 'both') and
                _number(d['fraction']) and 0 <= d['fraction'] <= 1)
    if action != 'reach' or fields != {'targets', 'path', 'preview'}:
        return False
    targets = d['targets']
    return (type(d['preview']) is bool and d['path'] in ('auto', 'line') and
            isinstance(targets, dict) and bool(targets) and set(targets) <= ARMS.keys() and
            all(map(_valid_target, targets.values())))


def _tool(yaw, side, name, state, rpy_deg=None):
    if name == 'tcp':
        return tcp_pose(state, side)[1], np.zeros(3)
    # Mirror the calibrated bent-finger point in the sagittal plane, not in world axes.
    sign = 1 if side == 'left' else -1
    curl = Rotation.from_euler('x', sign * 70., degrees=True)
    orientation = Rotation.from_euler('z', yaw - sign * math.pi/2) * curl
    if rpy_deg is not None:
        # Extrinsic rotation about pelvis heading axes. Offset stays in TCP coordinates.
        body = Rotation.from_euler('z', yaw)
        turn = Rotation.from_euler('xyz', rpy_deg, degrees=True)
        orientation = body * turn * body.inv() * orientation
    return np.roll(orientation.as_quat(), 1), curl.inv().apply([0., sign * .134, -.096])


def _body_vector(state, delta):
    vector = delta.copy()
    vector[:2] = delta[:2] @ rotation(pose(state)[2])
    return np.round(vector, 5).tolist()


def _relative(state, point):
    return _body_vector(state, point - state.root_position_w)


class Manipulation:
    """Lifetime of an invocation of run_task; point IDs are never recycled."""
    def __init__(self, walker):
        self.walker = walker
        self.anchors = {}
        self.sequence = 0
        self.clearance = None

    def measure(self, d, frame):
        state = self.walker.state()
        if (d['frame_id'] != frame.frame_id or frame.episode_id != self.walker._episode or
                frame.spec_version != 1 or not math.isclose(state.sim_time_s, frame.timestamp, rel_tol=0., abs_tol=1e-9)):
            return dict(reason='frame_mismatch')
        points = []
        for box, xyz in regions(frame, d['box'], d['kind']):
            self.sequence += 1
            name = f'p{self.sequence}'
            self.anchors[name] = xyz
            points.append(dict(ref=name, box=box, xyz=_relative(state, xyz)))
        return dict(reason='measured' if points else 'no_reliable_depth_region', points=points)

    def _collision(self, paths, linear):
        if self.clearance is None:
            from .clearance import ArmClearance
            self.clearance = ArmClearance(self.walker.pro)
        return self.clearance.check(self.walker.state(), paths, linear)

    def adjust(self, d, speed, timeout):
        state = self.walker.state()
        result = self.walker.adjust_stance(d['xy'], speed=speed, timeout=timeout)
        if result['duration']:
            self.anchors.clear()
        delta = _relative(state, self.walker.state().root_position_w)
        return dict(executed=bool(result['duration']), reason=result['reason'], reached=result['reached'],
                    movement_xy=delta[:2],
                    alternatives=result['alternatives'], depth_frames=result['depth_frames'],
                    position_error_m=result['position_error_m'], brake_distance_m=result['brake_distance_m'])

    def hand(self, d, cancel):
        side = d['side']
        opening = d['opening'] if 'opening' in d else d['fraction']
        if self.walker.controlled_arms:
            sides = ARMS if side == 'both' else (side,)
            hands = self.walker._grips({s: opening for s in sides})
            pair = self._collision({}, {n: a for hand in hands.values() for n, a in hand.items()})
            if pair:
                return dict(executed=False, reason='self_clearance', links=pair)
        if cancel is not None and cancel.is_set():
            return dict(executed=False, reason='cancelled')
        feedback = dict(joint_positions=self.walker.gripper(side, opening))
        if self.walker.controlled_arms:
            feedback.update(self.walker.interruption)
        return feedback

    def home(self, side, cancel):
        targets = self.walker._home_targets(side)
        if targets:
            pair = self._collision({}, targets)
            if pair:
                return dict(executed=False, reason='self_clearance', links=pair)
        if cancel is not None and cancel.is_set():
            return dict(executed=False, reason='cancelled')
        self.walker.home(side)
        feedback = dict(executed=True, controlled_arms=list(self.walker.controlled_arms),
                        arms_home=self.walker.arms_home, return_error_rad=self.walker.arm_return_errors)
        if self.walker.controlled_arms:
            feedback.update(self.walker.interruption)
            state = self.walker.state()
            feedback['tcp_at'] = {s: _relative(state, tcp_pose(state, s)[0]) for s in self.walker.controlled_arms}
        return feedback

    def reach(self, d, cancel):
        state = self.walker.state()
        yaw = pose(state)[2]
        targets, grips = {}, {}
        for side, t in d['targets'].items():
            quat, offset = _tool(yaw, side, t['tool'], state, t.get('rpy_deg'))
            if t['ref'] == 'current':
                source = tcp_pose(state, side, offset)[0]
            elif t['ref'] in self.anchors:
                source = self.anchors[t['ref']]
            else:
                return dict(executed=False, reason='unknown_reference')
            delta = np.asarray(t['delta'], dtype=float)
            delta[:2] = rotation(yaw) @ delta[:2]
            targets[side] = ArmTarget(source + delta, quat, offset)
            if t['tool'] == 'hook':
                grips[side] = .70
        # Never catch errors from a partially executed movement as a planning rejection.
        try:
            paths, hands, ticks = self.walker._plan_reach(targets, grips, d['path'], d['path'] == 'line')
        except UnreachablePath as error:
            return dict(executed=False, reason='unreachable_path', detail=str(error))
        pair = self._collision(paths, {n: a for hand in hands.values() for n, a in hand.items()})
        if pair:
            return dict(executed=False, reason='self_clearance', links=pair)
        if d['preview']:
            feedback = dict(executed=False, reason='feasible', motion_ticks=ticks)
            if self.clearance.preview_warning:
                feedback['tight_clearance'] = self.clearance.preview_warning
            return feedback
        if cancel is not None and cancel.is_set():
            return dict(executed=False, reason='cancelled')
        result = self.walker._follow_reach(paths, hands, ticks, guard=self.clearance)
        actual = self.walker.state()
        feedback = {}
        positions = dict(zip(actual.joint_names, actual.joint_position, strict=True))
        for side, item in result.items():
            point = np.array(item['at'])
            start = tcp_pose(state, side, targets[side].offset)[0]
            feedback[side] = dict(at=_relative(actual, point), reached=item['reached'],
                                  travel=_body_vector(state, point - start),
                                  remaining=_body_vector(state, targets[side].xyz - point),
                                  lag_mm=item['lag_mm'], angle_rad=item['angle_rad'],
                                  joints={n: float(positions[n]) for n in self.walker.pro.active_hands[side]})
            for key in ('interrupted', 'links', 'gap_mm'):
                if key in item:
                    feedback[side][key] = item[key]
        return dict(executed=True, arms=feedback)
