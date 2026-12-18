"""Small, dependency-light geometry primitives for world-frame references.

All public quaternion functions use scalar-first (wxyz) quaternions.  Functions
never mutate caller-owned arrays.
"""
from __future__ import annotations

import numpy as np

_EPS = 1.0e-12


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < _EPS):
        raise ValueError("zero-length quaternion")
    return q / norm


def continuous_quaternions(q: np.ndarray) -> np.ndarray:
    """Normalize and flip signs so consecutive samples share a hemisphere."""
    out = normalize_quaternion(q).copy()
    if out.ndim < 2 or out.shape[-1] != 4:
        raise ValueError("expected [..., time, 4] or [time, 4] quaternions")
    # Time is the first axis for motion arrays used by this project.
    for i in range(1, out.shape[0]):
        dots = np.sum(out[i - 1] * out[i], axis=-1, keepdims=True)
        out[i] = np.where(dots < 0.0, -out[i], out[i])
    return out


def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (aw * bw - ax * bx - ay * by - az * bz,
         aw * bx + ax * bw + ay * bz - az * by,
         aw * by - ax * bz + ay * bw + az * bx,
         aw * bz + ax * by - ay * bx + az * bw),
        axis=-1,
    )


def quaternion_rotate(q: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate vectors with broadcast-compatible wxyz quaternions."""
    q = normalize_quaternion(q)
    v = np.asarray(vectors, dtype=np.float64)
    xyz = q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + q[..., :1] * t + np.cross(xyz, t)


def yaw_quaternion(yaw: float | np.ndarray) -> np.ndarray:
    yaw = np.asarray(yaw, dtype=np.float64)
    half = 0.5 * yaw
    return np.stack((np.cos(half), np.zeros_like(half), np.zeros_like(half), np.sin(half)), axis=-1)


def quaternion_yaw(q: np.ndarray) -> np.ndarray:
    q = normalize_quaternion(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def slerp(a: np.ndarray, b: np.ndarray, fraction: float | np.ndarray) -> np.ndarray:
    """Shortest-arc SLERP with stable interpolation for nearby rotations."""
    a = normalize_quaternion(a)
    b = normalize_quaternion(b)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0.0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    f = np.asarray(fraction, dtype=np.float64)
    while f.ndim < dot.ndim:
        f = f[..., None]
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    close = sin_theta < 1.0e-7
    w0 = np.where(close, 1.0 - f, np.sin((1.0 - f) * theta) / np.where(close, 1.0, sin_theta))
    w1 = np.where(close, f, np.sin(f * theta) / np.where(close, 1.0, sin_theta))
    return normalize_quaternion(w0 * a + w1 * b)


def interpolate_quaternions(times: np.ndarray, q: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64)
    query = np.asarray(query_times, dtype=np.float64)
    q = continuous_quaternions(q)
    if times.ndim != 1 or len(times) != len(q) or len(times) < 1:
        raise ValueError("times and quaternions have incompatible shapes")
    if len(times) == 1:
        return np.broadcast_to(q[0], query.shape + q.shape[1:]).copy()
    right = np.searchsorted(times, query, side="right")
    right = np.clip(right, 1, len(times) - 1)
    left = right - 1
    denom = times[right] - times[left]
    fraction = np.divide(query - times[left], denom, out=np.zeros_like(query), where=denom > 0)
    fraction = np.clip(fraction, 0.0, 1.0)
    return slerp(q[left], q[right], fraction)


def angular_velocity(q: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """World-frame angular velocity from wxyz orientation samples."""
    q = continuous_quaternions(q)
    t = np.asarray(timestamps, dtype=np.float64)
    if len(t) != len(q) or np.any(np.diff(t) <= 0.0):
        raise ValueError("timestamps must be strictly increasing and match quaternions")
    if len(t) == 1:
        return np.zeros(q.shape[:-1] + (3,), dtype=np.float64)
    rel = normalize_quaternion(quaternion_multiply(q[1:], quaternion_conjugate(q[:-1])))
    angle = 2.0 * np.arctan2(np.linalg.norm(rel[..., 1:], axis=-1), np.clip(rel[..., 0], 0.0, 1.0))
    axis = np.divide(rel[..., 1:], np.linalg.norm(rel[..., 1:], axis=-1, keepdims=True),
                     out=np.zeros_like(rel[..., 1:]), where=np.linalg.norm(rel[..., 1:], axis=-1, keepdims=True) > _EPS)
    interval = axis * angle[..., None] / np.diff(t).reshape((-1,) + (1,) * (axis.ndim - 1))
    out = np.empty(q.shape[:-1] + (3,), dtype=np.float64)
    out[0], out[-1] = interval[0], interval[-1]
    if len(q) > 2:
        out[1:-1] = 0.5 * (interval[:-1] + interval[1:])
    return out


def apply_se2(points: np.ndarray, xy: np.ndarray, yaw: float) -> np.ndarray:
    """Apply one world SE(2) transform to 3-D points."""
    points = np.asarray(points, dtype=np.float64)
    translated = quaternion_rotate(yaw_quaternion(yaw), points)
    translated[..., :2] += np.asarray(xy, dtype=np.float64)
    return translated


def rotate_se2(vectors: np.ndarray, yaw: float) -> np.ndarray:
    return quaternion_rotate(yaw_quaternion(yaw), np.asarray(vectors, dtype=np.float64))


def compose_se2(first_xy: np.ndarray, first_yaw: float, second_xy: np.ndarray, second_yaw: float) -> tuple[np.ndarray, float]:
    """Compose transforms: result applies second, then first."""
    p = rotate_se2(np.r_[np.asarray(second_xy, dtype=np.float64), 0.0], first_yaw)[:2]
    return np.asarray(first_xy, dtype=np.float64) + p, float(first_yaw + second_yaw)
