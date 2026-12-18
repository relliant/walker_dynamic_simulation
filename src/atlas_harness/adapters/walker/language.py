"""Single-landmark navigation: language, multi-view grounding, approach and re-observation."""
import math
import re

import numpy as np

from atlas_harness.core.visual_goal import landmarks, select_landmark
from .navigation import pose


_NOUNS = {'箱子': 'box', '箱': 'box', '盒子': 'box', '方块': 'block', '冰箱': 'refrigerator',
          '烤箱': 'oven', '抽屉': 'drawer', '柜子': 'cabinet', '桌子': 'table', '椅子': 'chair',
          '沙发': 'sofa', '门': 'door', '水槽': 'sink', '垃圾桶': 'trash can'}
_COLORS = {'橙': 'orange', '橘': 'orange', '红': 'red', '黄': 'yellow', '绿': 'green', '蓝': 'blue', '紫': 'purple'}
_SELECT = {'左': 'left', '右': 'right', '近': 'nearest', '远': 'farthest'}


def parse_instruction(instruction):
    """Translate the supported Chinese command grammar or take an English noun phrase."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('expected a navigation instruction')
    text = ' '.join(instruction.lower().split()).rstrip('。.！!').rstrip()
    if not text.isascii():
        match = re.fullmatch(r'(?:请)?(?:走到|前往|去|靠近|导航到|移动到|找到)?(?:我)?'
                             r'(?:(?:最|较)?([左右远近])(?:边|侧|方|处)?的?)?(?:那个|那只|那台)?'
                             r'(?:([橙橘红黄绿蓝紫])色?的?)?(.+?)(?:的?前面|前方|跟前|前)?', text.replace(' ', ''))
        if not match or match[3] not in _NOUNS:
            raise ValueError('unsupported command; use a single landmark, e.g. 走到左边的橙色箱子前面')
        return (_COLORS.get(match[2], '') + ' ' + _NOUNS[match[3]]).strip(), _SELECT.get(match[1])
    text = re.sub(r'^(?:please )?(?:go to|walk to|approach|navigate to|move to|find) ', '', text)
    text = re.sub(r'^(?:the|a|an) ', '', text)
    if (not re.fullmatch(r"[a-z][a-z0-9 '-]*", text) or
            re.search(r"\b(not|no|never|don't|dont|do|then|and|or|behind|between|past|from|avoid|stop|turn|"
                      r"go|walk|approach|navigate|move|find|pick|push|pull|open|close|grab|take|to|around|"
                      r"before|after|instead|except|without|towards?|please)\b", text)):
        raise ValueError('expected one English navigation target')
    match = re.fullmatch(r'(?:(left|right|nearest|closest|farthest|furthest) )?(.+?)(?: on the (left|right))?', text)
    if ((match[1] and match[3]) or match[2] in ('the', 'a', 'an', *_COLORS.values()) or
            re.search(r'\b(left|right|nearest|closest|farthest|furthest|on)\b', match[2])):
        raise ValueError('expected one spatial selector and a landmark')
    selector = match[1] or match[3]
    return match[2], {'closest': 'nearest', 'furthest': 'farthest'}.get(selector, selector)


def navigate_to(walker, instruction, *, standoff, speed, timeout):
    query, selector = parse_instruction(instruction)
    if walker.detector is None:
        raise ValueError('configure a phrase detector before language navigation')
    initial = walker.state()
    start = pose(initial)
    head = walker.head_target
    floor_z = min(initial.body_pose_w[f'ankle_roll_{s}_link'][0][2] for s in 'lr') - .057
    result = dict(query=query, selector=selector, standoff_m=standoff, reached=False, verified=False,
                  vision_frames=0, navigation=None)

    def scan(angles, *, verifying=False):
        candidates = []
        try:
            for yaw in angles:
                if walker.head_target != (yaw, 0., 0.):
                    walker.posture(head=(yaw, 0., 0.))
                try:
                    frame = walker.look()
                except (ValueError, RuntimeError):
                    return None
                if not (np.isfinite(frame.depth) & (frame.depth > 0.) & (frame.depth <= 6.)).any():
                    return None
                result['vision_frames'] += 1
                boxes = walker.detector.boxes(frame.rgb, query)
                candidates.extend(landmarks(frame, query, boxes, floor_z, verifying=verifying))
            return candidates
        finally:
            if walker.standing and walker.head_target != head:
                walker.posture(head=head)

    def finish(reason):
        result.update(reason=reason, standing=walker.standing,
                      elapsed_s=round(walker.state().sim_time_s - initial.sim_time_s, 6))
        return result

    candidates = scan((0., 1.05, -1.05))
    if candidates is None:
        return finish('missing_depth')
    target, reason = select_landmark(candidates, start, selector)
    if reason:
        return finish(reason)
    delta = target.xy - start[:2]
    distance = np.linalg.norm(delta)
    if distance < .1:
        return finish('invalid_landmark')
    goal = target.xy - standoff * delta / distance
    result.update(landmark_xy_w=target.xy.tolist(), source_frame=target.frame_id,
                  source_box=target.box, score=target.score)
    nav = walker.navigate((*goal, math.atan2(delta[1], delta[0])), speed=speed, timeout=timeout)
    result['navigation'] = nav
    if not nav['reached']:
        return finish(nav['reason'])

    # Keep the original target identity; the leftmost/nearest instance can
    # change after a turn. Confirm against its world position, not a new rank.
    final = scan((0.,), verifying=True)
    if final is None:
        return finish('missing_depth')
    if not final:
        return finish('target_lost')
    match = min(final, key=lambda c: math.dist(c.xy, target.xy))
    actual = math.dist(match.xy, walker.state().root_position_w[:2])
    result.update(observed_standoff_m=actual, final_landmark_xy_w=match.xy.tolist(),
                  final_box=match.box, final_frame=match.frame_id)
    if math.dist(match.xy, target.xy) > .20 or abs(actual - standoff) > .15:
        return finish('target_mismatch')
    result.update(verified=True, reached=True)
    return finish(nav['reason'])
