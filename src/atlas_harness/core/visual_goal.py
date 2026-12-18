"""Ground a visible navigation landmark from one synchronized image and its calibration."""
from dataclasses import dataclass
import colorsys
import math

import numpy as np

from .grounding import RgbdFrame, backproject


@dataclass(frozen=True)
class Landmark:
    xy: np.ndarray
    score: float
    box: tuple[int, int, int, int]
    frame_id: int


_HUES = {'red': 0, 'orange': 22, 'yellow': 60, 'green': 120, 'blue': 225, 'purple': 280}


def _matches_color(query, rgb):
    # An adjective alone can score well on a wrong-colour instance of the
    # right noun. Check the central foreground, not the entire detector box.
    hue = _HUES.get(query.split()[0])
    if hue is None:
        return True
    h, s, _ = colorsys.rgb_to_hsv(*(np.median(rgb, axis=0) / 255.))
    return s >= .3 and abs(math.remainder(360*h - hue, 360)) < (11 if hue < 30 else 32)


def landmarks(frame: RgbdFrame, query, detections, floor_z, *, verifying=False):
    """Estimate the visible surface, not the hidden centre or extent of an object."""
    h, w = frame.depth.shape
    for score, bounds in detections:
        if not (0. <= score <= 1.) or not np.isfinite(bounds).all():
            raise ValueError('nonfinite or invalid landmark detection')
        x0, y0, x1, y1 = np.rint(bounds).astype(int)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError('landmark outside the source image')
        dx, dy = (x1-x0)//3, (y1-y0)//3
        # Never steer from a side-clipped box. After docking, a large appliance
        # can fill the image. Its central patch must straddle the optical axis
        # and the caller still checks it against the original world position.
        if x0 <= 1 or x1 >= w-1:
            if not verifying or not x0 + dx <= frame.intrinsic[0, 2] < x1 - dx:
                continue
        mask = np.zeros((h, w), dtype=bool)
        mask[y0+dy:y1-dy, x0+dx:x1-dx] = True
        valid = mask & np.isfinite(frame.depth) & (frame.depth > 0.) & (frame.depth <= 6.)
        points = backproject(frame, valid)
        if len(points) < 9:
            continue
        # Reject holes, a floor-only box and mixed foreground/background patches.
        xy = points[:, :2]
        near = np.linalg.norm(xy - np.median(xy, axis=0), axis=1) < .25
        near &= (points[:, 2] > floor_z + .055) & (points[:, 2] < floor_z + 2.5)
        if near.sum() < .55 * mask.sum() or not _matches_color(query, frame.rgb[valid][near]):
            continue
        yield Landmark(np.median(xy[near], axis=0), float(score),
                       tuple(map(int, (x0, y0, x1, y1))), frame.frame_id)


def select_landmark(observations, start, selector):
    """Resolve a spatial description in the initial pelvis frame, not each head view."""
    unique = []
    for item in sorted(observations, key=lambda p: -p.score):
        if all(math.dist(item.xy, old.xy) > .20 for old in unique):
            unique.append(item)
    if not unique:
        return None, 'target_not_found'
    if selector is None:
        return (unique[0], None) if len(unique) == 1 else (None, 'ambiguous_target')
    delta = np.array([item.xy for item in unique]) - start[:2]
    angular = selector in ('left', 'right')
    if angular:
        values = (np.arctan2(delta[:, 1], delta[:, 0]) - start[2] + np.pi) % (2*np.pi) - np.pi
    else:
        values = np.linalg.norm(delta, axis=1)
    if selector in ('right', 'nearest'):
        values = -values
    order = np.argsort(values)
    if angular and values[order[-1]] <= .04:
        return None, 'target_not_found'
    if len(order) > 1 and values[order[-1]] - values[order[-2]] < (.06 if angular else .12):
        return None, 'ambiguous_target'
    return unique[order[-1]], None
