"""Measurements of model-selected regions, using a single calibrated head frame."""
import numpy as np
from scipy import ndimage

from atlas_harness.core.grounding import backproject


def _rails(frame, box, vertical):
    """Measure local visible strips bounded by two depth steps across the rail."""
    x0, y0, x1, y1 = box
    depth = frame.depth[y0:y1, x0:x1]
    # Each row is a cross-section. Along the rail the ROI may clip either end.
    rows = depth if vertical else depth.T
    valid = np.isfinite(rows) & (rows > 0)
    edges = np.diff(np.where(valid, rows, np.nan), axis=1)
    strips = np.zeros_like(rows, bool)
    for i, edge in enumerate(edges):
        jumps = np.flatnonzero(np.abs(edge) > .02)
        for a, b in zip(jumps, jumps[1:]):
            if edge[a] >= 0 or edge[b] <= 0 or b-a < 3:
                continue
            section = rows[i, a+1:b+1]
            if valid[i, a+1:b+1].all() and section.max() <= 2. and np.ptp(section) < .065:
                strips[i, a+1:b+1] = True

    labels, _ = ndimage.label(strips, np.ones((3, 3)))
    mask = np.zeros_like(frame.depth, bool)
    for label, (along, across) in enumerate(ndimage.find_objects(labels), 1):
        if along.stop - along.start < 12:
            continue
        # Check the neighbourhood of the requested point. Bends and end mounts
        # can be much wider than the local shaft in a long selection.
        mid = (along.start + along.stop) // 2
        along = slice(max(along.start, mid-50), min(along.stop, mid+51))
        part = labels[along, across] == label
        if part.shape[0] < 1.5 * np.median(part.sum(axis=1)):
            continue
        cols = np.flatnonzero(part.any(axis=0))
        across = slice(across.start + int(cols[0]), across.start + int(cols[-1]) + 1)
        ys, xs = (along, across) if vertical else (across, along)
        part = labels[along, across] == label
        mask.fill(False)
        roi = np.s_[y0+ys.start:y0+ys.stop, x0+xs.start:x0+xs.stop]
        mask[roi] = part if vertical else part.T
        xyz = backproject(frame, mask, max_depth=2.)
        centre = np.median(xyz, axis=0)
        _, _, axes = np.linalg.svd(xyz - centre, full_matrices=False)
        length, width, thickness = np.ptp((xyz - centre) @ axes.T, axis=0)
        if length < max(.04, 1.5 * width) or max(width, thickness) > .075:
            continue
        # Use the middle cross-section of a curved strip, not the centroid of the arc.
        mid = (along.stop - along.start) // 2
        local = np.zeros_like(part)
        local[mid-2:mid+3] = part[mid-2:mid+3]
        mask[roi] = local if vertical else local.T
        patch = backproject(frame, mask, max_depth=2.)
        yield [x0+xs.start, y0+ys.start, x0+xs.stop, y0+ys.stop], np.median(patch, axis=0)


def regions(frame, box, kind):
    """Yield (xyxy, point_w) without deciding which visible instance to use."""
    x0, y0, x1, y1 = box
    h, w = frame.depth.shape
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        return
    if kind in ('horizontal', 'vertical'):
        yield from _rails(frame, box, kind == 'vertical')
        return
    mask = np.zeros((h, w), dtype=bool)
    roi = np.s_[y0:y1, x0:x1]
    if kind == 'surface':
        mask[roi] = True
        xyz = backproject(frame, mask, max_depth=2.)
        if len(xyz) >= 9:
            patch = xyz[np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1) < .05]
            if len(patch) >= max(9, .6 * mask.sum()):
                yield box, np.median(patch, axis=0)
        return

    # Break vertical connections to a door edge before measuring a thin metal bar.
    rgb = frame.rgb[roi]
    dark = (rgb.max(axis=2) < 70) & (np.ptp(rgb, axis=2) < 17)
    runs = ndimage.binary_opening(dark, np.ones((1, 7)))
    labels, _ = ndimage.label(ndimage.binary_dilation(runs) & dark, np.ones((3, 3)))
    for label, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        width = xs.stop - xs.start
        if width < max(20, 2 * (ys.stop - ys.start)):
            continue
        if xs.start == 0 or xs.stop == x1-x0 or ys.start == 0 or ys.stop == y1-y0:
            continue  # clipped bar: the centre of the missing section is unknown
        mask[roi] = labels == label
        xyz = backproject(frame, mask, max_depth=2.)
        if len(xyz) < 25:
            continue
        level = xyz[np.abs(xyz[:, 2] - np.median(xyz[:, 2])) < .008]
        if len(level) < max(25, .6 * mask.sum()):
            continue
        centre = np.median(level, axis=0)
        # Reject disconnected surfaces, large panels and oblique depth edges.
        xy = level[:, :2] - centre[:2]
        _, _, axes = np.linalg.svd(xy, full_matrices=False)
        length, thickness = np.ptp(xy @ axes.T, axis=0)
        if not .075 <= length <= .35 or thickness > .05:
            continue
        # Median depth samples on the visible top of the round bar are above its axis.
        centre[2] -= .004
        yield [x0+xs.start, y0+ys.start, x0+xs.stop, y0+ys.stop], centre
