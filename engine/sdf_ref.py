"""CPU (numpy) reference implementation of the scene SDF.

Mirrors shaders/sdf_lib.glsl exactly. Used for mouse picking, gameplay raycasts,
tests (GPU vs CPU agreement) and later the SDF-based character controller.
"""
from __future__ import annotations

import numpy as np

from .edits import EDIT_DTYPE, Op, Shape


def _len(v):
    return np.sqrt(np.sum(v * v, axis=-1))


def shape_distance(shape: int, p: np.ndarray, prm: np.ndarray) -> np.ndarray:
    """Distance for points p (N,3) in the edit's local space."""
    if shape == Shape.SPHERE:
        return _len(p) - prm[0]
    if shape == Shape.BOX:
        q = np.abs(p) - prm[:3] + prm[3]
        return _len(np.maximum(q, 0.0)) + np.minimum(q.max(axis=-1), 0.0) - prm[3]
    if shape == Shape.CAPSULE:
        q = p.copy()
        q[:, 1] -= np.clip(q[:, 1], -prm[0], prm[0])
        return _len(q) - prm[1]
    if shape == Shape.TORUS:
        qx = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2) - prm[0]
        return np.sqrt(qx * qx + p[:, 1] ** 2) - prm[1]
    if shape == Shape.CYLINDER:
        dx = np.abs(np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2)) - prm[0]
        dy = np.abs(p[:, 1]) - prm[1]
        return np.minimum(np.maximum(dx, dy), 0.0) + np.sqrt(
            np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2)
    raise ValueError(shape)


def edit_distance(rec, p: np.ndarray) -> np.ndarray:
    inv = rec["inv"].astype(np.float64)
    lp = p @ inv[:, :3].T + inv[:, 3]
    return shape_distance(int(rec["info"][0]), lp, rec["params"].astype(np.float64)) * float(rec["misc"][1])


def apply_op(d: np.ndarray, s: np.ndarray, op: int, k: float) -> np.ndarray:
    if op == Op.UNION:
        if k < 1e-5:
            return np.minimum(d, s)
        h = np.clip(0.5 + 0.5 * (d - s) / k, 0.0, 1.0)
        return d + (s - d) * h - k * h * (1.0 - h)
    if op == Op.SUBTRACT:
        if k < 1e-5:
            return np.maximum(d, -s)
        h = np.clip(0.5 - 0.5 * (d + s) / k, 0.0, 1.0)
        return d + (-s - d) * h + k * h * (1.0 - h)
    if op == Op.INTERSECT:
        if k < 1e-5:
            return np.maximum(d, s)
        h = np.clip(0.5 - 0.5 * (d - s) / k, 0.0, 1.0)
        return d + (s - d) * h + k * h * (1.0 - h)
    raise ValueError(op)


def scene_distance(packed: np.ndarray, p: np.ndarray, ground: float | None = 0.0) -> np.ndarray:
    """Fold all edits in order. p: (N,3) -> (N,)"""
    p = np.atleast_2d(np.asarray(p, dtype=np.float64))
    d = (p[:, 1] - ground) if ground is not None else np.full(len(p), 1e9)
    for rec in packed:
        s = edit_distance(rec, p)
        d = apply_op(d, s, int(rec["info"][1]), float(rec["misc"][0]))
    return d


def raymarch(packed: np.ndarray, origin, direction, ground: float | None = 0.0,
             max_dist: float = 500.0, max_steps: int = 256, eps: float = 1e-3):
    """Sphere-trace one ray. Returns hit distance t or None."""
    o = np.asarray(origin, dtype=np.float64)
    rd = np.asarray(direction, dtype=np.float64)
    rd = rd / np.linalg.norm(rd)
    t = 0.0
    for _ in range(max_steps):
        d = float(scene_distance(packed, (o + rd * t)[None], ground)[0])
        if abs(d) < eps * max(1.0, t * 0.01):
            return t
        t += d
        if t > max_dist:
            return None
    return None


def pick_edit(packed: np.ndarray, point) -> int | None:
    """Index of the edit whose own surface is closest to `point` (None if far from all)."""
    if len(packed) == 0:
        return None
    p = np.asarray(point, dtype=np.float64)[None]
    best, best_d = None, np.inf
    for i, rec in enumerate(packed):
        d = abs(float(edit_distance(rec, p)[0]))
        if d < best_d:
            best, best_d = i, d
    return best if best_d < 0.5 else None
