"""Local, observed-floor routing for level terrain. No simulator or scene metadata."""
from __future__ import annotations

from heapq import heappop, heappush
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .grounding import RgbdFrame, backproject


class FloorMap:
    """Rolling depth map for a single trip through a static scene, in world XY.

    Only directly observed ground supports a route. Keep obstacle evidence even
    when a later view sees ground beneath an overhanging surface.
    """
    resolution = .08
    half_size = 90
    clearance = .56
    preferred = .80
    support = .32
    UNKNOWN, FLOOR, OCCUPIED = 0, 1, 2

    def __init__(self, start_xy, floor_z):
        self.floor_z = floor_z
        self.center = self._key(start_xy)
        self.cells = np.zeros((2*self.half_size+1,)*2, dtype=np.uint8)
        # Seed only the current stance under the camera's close blind spot.
        self.cells[self._distance_from_center() <= .42] = self.FLOOR

    def _distance_from_center(self):
        x = np.arange(-self.half_size, self.half_size+1) * self.resolution
        return np.hypot(x[:, None], x[None, :])

    def _key(self, xy):
        return np.rint(np.asarray(xy) / self.resolution).astype(int)

    def _recenter(self, xy):
        center = self._key(xy)
        shift = self.center - center
        if not shift.any():
            return
        self.cells = np.roll(self.cells, shift, axis=(0, 1))
        for axis, n in enumerate(shift):
            if n:
                edge = slice(None, n) if n > 0 else slice(n, None)
                self.cells.swapaxes(0, axis)[edge] = self.UNKNOWN
        self.center = center

    def integrate(self, frame: RgbdFrame, pelvis_xy, link_centers=()) -> bool:
        """Fuse synchronized optical depth. False means no usable depth evidence."""
        self._recenter(pelvis_xy)
        mask = np.zeros_like(frame.depth, dtype=bool)
        mask[::2, ::3] = True
        xyz = backproject(frame, mask, max_depth=6.)
        height = xyz[:, 2] - self.floor_z
        radius = np.linalg.norm(xyz[:, :2] - pelvis_xy, axis=1)
        ground = np.abs(height) < .04
        # Suppress self-returns from swinging arms using measured link poses.
        solid = (height > .055) & (height < 1.95)
        near = solid & (radius < .90)
        if len(link_centers) and near.any():
            solid[near] = cKDTree(link_centers).query(xyz[near])[0] > .15
        keys = self._key(xyz[:, :2]) - self.center + self.half_size
        valid = (radius <= 6.) & (ground | solid)
        if not valid.any():
            return False
        x, y = keys[valid].T
        np.maximum.at(self.cells, (x, y), np.where(solid[valid], self.OCCUPIED, self.FLOOR))
        return True

    def route(self, xy, goal_xy, previous=None):
        """Return a visible steering point, whether the whole line is clear, and a stop reason.

        If the destination is occluded or beyond the map, advance only to a
        reachable observation boundary. Replan as new floor comes into view.
        """
        self._recenter(xy)
        start = (self.half_size, self.half_size)
        goal = (np.asarray(goal_xy) / self.resolution - self.center + self.half_size)
        obstacle = self.cells == self.OCCUPIED
        distance = (ndimage.distance_transform_edt(~obstacle) * self.resolution if obstacle.any()
                    else np.full(self.cells.shape, np.inf))
        support = ndimage.distance_transform_edt(self.cells == self.FLOOR) * self.resolution
        safe = (distance >= self.clearance) & (support >= self.support)
        if not safe[start]:
            return None, False, 'insufficient_clearance'
        inside = np.all((goal >= 0) & (goal < len(safe)-1))
        end = tuple(np.rint(goal).astype(int)) if inside else None
        if inside and distance[end] < self.clearance:
            return None, False, 'goal_blocked'
        # A 4-connected component and corner checks forbid diagonal squeezing.
        labels, _ = ndimage.label(safe)
        reachable = labels == labels[start]
        if inside and reachable[end]:
            if _visible(safe & (distance >= min(self.preferred, distance[start], distance[end])), start, end):
                return np.asarray(goal_xy).copy(), True, None
        else:
            points = np.argwhere(reachable)
            cost = np.linalg.norm(points - goal, axis=1) + .1*np.linalg.norm(points - start, axis=1)
            end = tuple(points[cost.argmin()])
            if math.dist(end, start)*self.resolution < .35:
                return None, False, 'no_observed_route'
        # Retain a safe turn across gait sway rather than alternating between
        # two equally short detours around the same object.
        if previous is not None and math.dist(previous, xy) > .36:
            old = self._key(previous) - self.center + self.half_size
            if np.all((0 <= old) & (old < len(safe))) and _visible(safe, start, old):
                return previous, False, None
        penalty = 1. + 4.*np.maximum(0., (self.preferred - distance) / (self.preferred - self.clearance))
        path = _astar(safe, penalty, start, end)
        # Shortcuts must preserve the body margin. Do not smooth across a corner.
        comfortable = safe & (distance >= min(self.preferred, distance[start]))
        waypoint = path[1]
        for point in reversed(path[2:]):
            if _visible(comfortable, start, point):
                waypoint = point
                break
        return (np.asarray(waypoint) + self.center - self.half_size)*self.resolution, False, None


def _visible(allowed, start, end):
    # Supercover, including the two adjacent cells when crossing a corner.
    samples = np.linspace(start, end, 2*max(abs(a-b) for a, b in zip(start, end))+1)
    lo, hi = np.floor(samples).astype(int), np.ceil(samples).astype(int)
    return all(allowed[x, y].all() for x in (lo[:, 0], hi[:, 0]) for y in (lo[:, 1], hi[:, 1]))


def _astar(safe, penalty, start, end):
    """Eight-connected weighted distance with an admissible Euclidean heuristic."""
    frontier = [(math.dist(start, end), 0., start)]
    costs = {start: 0.}
    previous = {}
    while frontier:
        _, cost, current = heappop(frontier)
        if cost > costs[current]:
            continue
        if current == end:
            path = [current]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return path[::-1]
        x, y = current
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (-1, 1), (1, -1)):
            nxt = x+dx, y+dy
            if not (0 <= nxt[0] < safe.shape[0] and 0 <= nxt[1] < safe.shape[1]):
                continue
            if not (safe[nxt] and safe[x+dx, y] and safe[x, y+dy]):
                continue
            new = cost + math.hypot(dx, dy)*penalty[nxt]
            if new < costs.get(nxt, math.inf):
                previous[nxt], costs[nxt] = current, new
                heappush(frontier, (new + math.dist(nxt, end), new, nxt))
    raise RuntimeError('inconsistent connected floor region')
