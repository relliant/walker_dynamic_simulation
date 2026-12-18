"""RGB-D geometry. Points are observed surfaces, never simulator object poses."""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import numpy as np

from .geometry import quaternion_rotate


@dataclass(frozen=True)
class RgbdFrame:
    frame_id: int
    episode_id: int
    spec_version: int
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray
    intrinsic: np.ndarray
    camera_position: np.ndarray
    camera_quaternion_wxyz: np.ndarray
    # The supplied orientation MUST be camera optical: +x right,+y down,+z forward.

    def __post_init__(self):
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError("RGB must be uint8 HWC with three channels")
        if self.depth.shape != self.rgb.shape[:2] or self.intrinsic.shape != (3, 3):
            raise ValueError("depth, RGB and camera intrinsics must belong to the same frame")
        if not np.isfinite(self.intrinsic).all() or min(self.intrinsic[0, 0], self.intrinsic[1, 1]) <= 0:
            raise ValueError("invalid camera intrinsic matrix")
        if self.camera_position.shape != (3,) or self.camera_quaternion_wxyz.shape != (4,):
            raise ValueError("camera capture pose must be a single optical world pose")
        if not np.isfinite(self.camera_position).all() or not np.isfinite(self.camera_quaternion_wxyz).all():
            raise ValueError("nonfinite camera pose")


@dataclass(frozen=True)
class Segmentation:
    frame_id: int
    episode_id: int
    spec_version: int
    phrase: str
    masks: np.ndarray
    scores: np.ndarray
    boxes: np.ndarray


def backproject(frame: RgbdFrame, mask: np.ndarray, *, stride: int = 1,
                max_depth: float = 6.0) -> np.ndarray:
    """Use image-plane distance, not ray range; do not infer occluded surfaces."""
    if mask.shape != frame.depth.shape or stride < 1:
        raise ValueError("mask shape or sampling stride invalid")
    valid = mask.astype(bool) & np.isfinite(frame.depth) & (frame.depth > 0) & (frame.depth <= max_depth)
    yy, xx = np.nonzero(valid)
    yy, xx = yy[::stride], xx[::stride]
    z = frame.depth[yy, xx]
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    rays = pixels @ np.linalg.inv(frame.intrinsic).T
    optical = rays * (z / rays[:, 2])[:, None]
    return quaternion_rotate(frame.camera_quaternion_wxyz, optical) + frame.camera_position


def segmented_clouds(frame: RgbdFrame, result: Segmentation, *, min_score: float = .5) -> list[np.ndarray]:
    if (frame.frame_id, frame.episode_id, frame.spec_version) != (result.frame_id, result.episode_id, result.spec_version):
        raise ValueError("stale segmentation cannot be fused with another depth frame")
    masks = np.asarray(result.masks)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3 or masks.shape[1:] != frame.depth.shape or len(masks) != len(result.scores):
        raise ValueError("invalid SAM mask dimensions")
    return [backproject(frame, mask) for mask, score in zip(masks, result.scores) if score >= min_score]


@dataclass(frozen=True)
class SupportSurface:
    normal: np.ndarray
    offset: float
    observed_points: np.ndarray
    residual_std: float
    timestamp: float

    def supports(self, points: np.ndarray, *, tolerance: float = .015) -> bool:
        """Require near-plane points within the observed convex footprint, not a GT AABB."""
        if len(points) < 3:
            return False
        from scipy.spatial import ConvexHull
        xy = self.observed_points[:, :2]
        try:
            hull = ConvexHull(xy)
        except Exception:
            return False
        inside = np.all(points[:, :2] @ hull.equations[:, :2].T + hull.equations[:, 2] <= -tolerance, axis=1)
        distances = points @ self.normal + self.offset
        return bool(inside.all() and np.all(np.abs(distances) <= tolerance))


def fit_support(points: np.ndarray, timestamp: float, *, min_points: int = 40,
                tolerance: float = .01, trials: int = 80) -> SupportSurface | None:
    p = np.asarray(points, dtype=float)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < min_points:
        return None
    rng = np.random.default_rng(0)
    best = np.zeros(len(p), dtype=bool)
    for _ in range(trials):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-8 or abs(n[2] / length) < .97:
            continue
        n /= length
        mask = np.abs((p - a) @ n) <= tolerance
        if mask.sum() > best.sum():
            best = mask
    if best.sum() < min_points or best.mean() < .5:
        return None
    observed = p[best]
    center = observed.mean(axis=0)
    _, _, vt = np.linalg.svd(observed - center, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    if normal[2] < .97:
        return None
    offset = -float(normal @ center)
    return SupportSurface(normal, offset, observed, float(np.std(observed @ normal + offset)), timestamp)


@dataclass(frozen=True)
class SurfaceObservation:
    timestamp: float
    points: np.ndarray
    camera_position: np.ndarray


class EntityTrack:
    """Bounded geometric observations of an already-associated semantic entity.

    Association is supplied by the caller. This class does not identify multiple
    similarly labelled boxes by nearest-centroid guesses.
    """
    def __init__(self, entity_id: str, capacity: int = 6, max_age: float = 2.0):
        self.entity_id = entity_id
        self.max_age = max_age
        self.observations: deque[SurfaceObservation] = deque(maxlen=capacity)

    def update(self, points: np.ndarray, frame: RgbdFrame) -> None:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("entity cloud must be finite [N,3]")
        if self.observations and frame.timestamp <= self.observations[-1].timestamp:
            raise ValueError("entity observations must advance in capture time")
        self.observations.append(SurfaceObservation(frame.timestamp, points[::max(1, len(points)//2000)].copy(), frame.camera_position.copy()))

    def observed_bounds(self, now: float) -> tuple[np.ndarray, np.ndarray] | None:
        clouds = [o.points for o in self.observations if now - o.timestamp <= self.max_age and len(o.points)]
        if not clouds:
            return None
        p = np.concatenate(clouds)
        # These bounds describe visible samples, not a completed box volume.
        return np.quantile(p, .02, axis=0), np.quantile(p, .98, axis=0)

    def opposing_contacts(self, now: float, closing_axis: np.ndarray,
                          *, min_width: float = .05, max_width: float = .5) -> np.ndarray | None:
        """Return contacts only if two opposing faces have actually been observed.

        Excludes moving objects: caller must reset the track when object motion
        is detected, otherwise multi-view fusion would invent enlarged geometry.
        """
        obs = [o for o in self.observations if now - o.timestamp <= self.max_age and len(o.points) >= 30]
        if len(obs) < 2:
            return None
        axis = np.array(closing_axis, dtype=float, copy=True)
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            raise ValueError("zero closing axis")
        axis /= norm
        contacts = []
        for side in (-1, 1):
            candidates = []
            for o in obs:
                center = np.median(o.points, axis=0)
                view = o.camera_position - center
                view /= max(np.linalg.norm(view), 1e-8)
                if side * float(view @ axis) < .6:
                    continue
                projection = o.points @ axis
                bound = np.quantile(projection, .9 if side > 0 else .1)
                face = o.points[np.abs(projection - bound) < .015]
                if len(face) >= 20:
                    candidates.append(np.median(face, axis=0))
            if not candidates:
                return None
            contacts.append(np.median(candidates, axis=0))
        width = float((contacts[1] - contacts[0]) @ axis)
        return np.asarray(contacts) if min_width <= width <= max_width else None
