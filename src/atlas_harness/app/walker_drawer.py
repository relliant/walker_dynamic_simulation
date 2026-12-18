"""Reproducible Scene13 example using only public Walker commands and one head RGB-D frame."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from atlas_harness.core.grounding import backproject


def locate_handle(frame):
    """Find the dark horizontal bar nearest the image centre in this kitchen view."""
    h, w = frame.depth.shape
    dark_metal = (frame.rgb.max(axis=2) < 70) & (np.ptp(frame.rgb, axis=2) < 17)
    labels, _ = ndimage.label(dark_metal, np.ones((3, 3)))
    candidates = []
    for label, (y, x) in enumerate(ndimage.find_objects(labels), 1):
        width = x.stop - x.start
        if y.start < h/2 or y.stop >= h or width < max(35, 2*(y.stop - y.start)):
            continue
        pts = backproject(frame, labels == label)
        if len(pts) < 35:
            continue
        pts = pts[np.abs(pts[:, 2] - np.median(pts[:, 2])) < .008]
        if len(pts) < 35 or not .14 <= np.ptp(pts[:, 0]) <= .22:
            continue
        # The visible top of the round bar lies about 4 mm above its centre.
        centre = np.median(pts, axis=0) - [0., 0., .004]
        candidates.append((abs((x.start + x.stop - w)/2), centre))
    if not candidates:
        raise RuntimeError('no horizontal drawer handle in the head RGB-D view')
    return min(candidates, key=lambda item: item[0])[1]


def open_drawer(walker, report):
    """Fixed demonstration for the original kitchen spawn and world-aligned drawers."""
    position = walker.dock(by=(-.20, -.18, 0.))
    report('position', position)
    if not position['reached']:
        raise RuntimeError('Walker missed the drawer approach pose')
    walker.posture(head=(0., .4, 0.))
    frame = walker.look()
    handle = locate_handle(frame)
    report('observe', dict(handle_w=handle.tolist(), frame_time_s=frame.timestamp))

    # Fingers face down and curl toward the base. This virtual point is at the
    # inside of the bent fingers for the chosen opening, expressed in left TCP.
    rotation = Rotation.from_euler('x', 70., degrees=True)
    quat = np.roll(rotation.as_quat(), 1)
    offset = rotation.inv().apply([0., .134, -.096])
    for phase, delta in (
        ('approach', (0., -.09, .057)),
        ('above', (0., 0., .05)),
        ('hook', (0., 0., 0.)),
        ('pull', (0., -.15, 0.)),
        ('release', (0., -.142, .055)),
        ('clear', (-.13, -.17, .055)),
    ):
        first = phase == 'approach'
        result = walker.goto('left', handle + delta, quat=quat, offset=offset,
                            grip=.70 if first else None, path='auto' if first else 'line', gentle=not first)
        report(phase, result)
        # Allow passive deflection against the bar. The simulator scores the task separately.
        if result['lag_mm'] > (15. if phase == 'pull' else 5.) or result['angle_rad'] > .035:
            raise RuntimeError(f'arm tracking error during {phase}')
    walker.home()
    walker.gripper('left', 'open')
    report('retreat', walker.move(-.15, duration=1.5))
