"""SDF edits: the scene is an ordered list of these (PLAN.md §1.1, §5.5).

Keep the enums and the packed layout in sync with shaders/sdf_lib.glsl.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np


class Shape(IntEnum):
    SPHERE = 0
    BOX = 1
    CAPSULE = 2
    TORUS = 3
    CYLINDER = 4


class Op(IntEnum):
    UNION = 0
    SUBTRACT = 1
    INTERSECT = 2


# 96 bytes, matches `struct Edit` in sdf_lib.glsl (std430, vec4/uvec4 only).
EDIT_DTYPE = np.dtype([
    ("inv", np.float32, (3, 4)),
    ("params", np.float32, 4),
    ("misc", np.float32, 4),
    ("info", np.uint32, 4),
])
assert EDIT_DTYPE.itemsize == 96

# Default shape parameters (see sdShape in sdf_lib.glsl).
DEFAULT_PARAMS = {
    Shape.SPHERE: (0.5, 0, 0, 0),             # radius
    Shape.BOX: (0.4, 0.4, 0.4, 0.02),         # half extents, rounding
    Shape.CAPSULE: (0.4, 0.25, 0, 0),         # half height, radius
    Shape.TORUS: (0.5, 0.15, 0, 0),           # major, minor radius
    Shape.CYLINDER: (0.35, 0.4, 0, 0),        # radius, half height
}


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(angle * 0.5)
    return np.array([*(axis * s), np.cos(angle * 0.5)])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


@dataclass
class Edit:
    shape: Shape = Shape.SPHERE
    op: Op = Op.UNION
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    scale: float = 1.0
    params: tuple = None
    smooth: float = 0.0
    material: int = 0
    flags: int = 0

    def __setattr__(self, name, value):
        # Any field assignment bumps the version so packed/AABB caches can be reused.
        object.__setattr__(self, name, value)
        if name != "_cache":
            object.__setattr__(self, "_cache", None)

    def cached(self):
        """(packed record bytes, aabb lo, aabb hi), recomputed only after a field changes.
        Note: mutate fields by assignment (e.position = ...), not in place."""
        c = self.__dict__.get("_cache")
        if c is None:
            lo, hi = self.aabb()
            c = (self.pack().tobytes(), lo, hi)
            object.__setattr__(self, "_cache", c)
        return c

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.rotation = np.asarray(self.rotation, dtype=np.float64)
        if self.params is None:
            self.params = DEFAULT_PARAMS[Shape(self.shape)]
        self.params = tuple(float(v) for v in self.params) + (0.0,) * (4 - len(self.params))

    # ------------------------------------------------------------------ transforms
    def rotation_matrix(self) -> np.ndarray:
        q = self.rotation / np.linalg.norm(self.rotation)
        return quat_to_mat3(q)

    def inverse_affine(self) -> np.ndarray:
        """3x4 world->local matrix (local = R^T (p - t) / s)."""
        inv3 = self.rotation_matrix().T / self.scale
        out = np.empty((3, 4))
        out[:, :3] = inv3
        out[:, 3] = -inv3 @ self.position
        return out

    def local_half_extents(self) -> np.ndarray:
        p = self.params
        s = Shape(self.shape)
        if s == Shape.SPHERE:
            return np.array([p[0]] * 3)
        if s == Shape.BOX:
            return np.array(p[:3])
        if s == Shape.CAPSULE:
            return np.array([p[1], p[0] + p[1], p[1]])
        if s == Shape.TORUS:
            return np.array([p[0] + p[1], p[1], p[0] + p[1]])
        if s == Shape.CYLINDER:
            return np.array([p[0], p[1], p[0]])
        raise ValueError(s)

    def aabb(self, pad: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """World AABB, inflated by the smooth radius (edits influence that far) and `pad`."""
        he = self.local_half_extents() * self.scale
        R = self.rotation_matrix()
        world_he = np.abs(R) @ he
        infl = world_he + self.smooth + pad
        return self.position - infl, self.position + infl

    def pack(self) -> np.ndarray:
        rec = np.zeros((), dtype=EDIT_DTYPE)
        rec["inv"] = self.inverse_affine()
        rec["params"] = self.params
        rec["misc"] = (self.smooth, self.scale, 0.0, 0.0)
        rec["info"] = (int(self.shape), int(self.op), self.material, self.flags)
        return rec


def pack_edits(edits: list[Edit]) -> np.ndarray:
    arr = np.zeros(max(len(edits), 1), dtype=EDIT_DTYPE)
    for i, e in enumerate(edits):
        arr[i] = e.pack()
    return arr[: len(edits)] if edits else arr[:0]
