"""Fly camera: right-mouse drag to look, WASD to move, Q/E down/up, Shift = fast."""
from __future__ import annotations

import math

import glm
import numpy as np


class FlyCamera:
    def __init__(self, position=(0.0, 2.0, 6.0), yaw=-90.0, pitch=-12.0, fov=70.0):
        self.position = glm.vec3(*position)
        self.yaw = yaw        # degrees, -90 looks down -Z
        self.pitch = pitch
        self.fov = fov
        self.near, self.far = 0.05, 5000.0
        self.speed = 5.0
        self.sensitivity = 0.15
        self.aspect = 16 / 9

    @property
    def forward(self) -> glm.vec3:
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        return glm.normalize(glm.vec3(math.cos(y) * math.cos(p), math.sin(p), math.sin(y) * math.cos(p)))

    @property
    def right(self) -> glm.vec3:
        return glm.normalize(glm.cross(self.forward, glm.vec3(0, 1, 0)))

    def look(self, dx: float, dy: float):
        self.yaw += dx * self.sensitivity
        self.pitch = max(-89.0, min(89.0, self.pitch - dy * self.sensitivity))

    def move(self, keys_down: set, dt: float, fast: bool):
        v = glm.vec3(0)
        f, r = self.forward, self.right
        if "w" in keys_down: v += f
        if "s" in keys_down: v -= f
        if "d" in keys_down: v += r
        if "a" in keys_down: v -= r
        if "e" in keys_down: v.y += 1
        if "q" in keys_down: v.y -= 1
        if glm.length(v) > 0:
            self.position += glm.normalize(v) * self.speed * (6.0 if fast else 1.0) * dt

    def view(self) -> glm.mat4:
        return glm.lookAt(self.position, self.position + self.forward, glm.vec3(0, 1, 0))

    def proj(self) -> glm.mat4:
        return glm.perspective(glm.radians(self.fov), self.aspect, self.near, self.far)

    def inv_view_proj(self) -> glm.mat4:
        return glm.inverse(self.proj() * self.view())

    def ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """World ray through normalized screen coords (u, v in [0,1], v up)."""
        ivp = self.inv_view_proj()
        w = ivp * glm.vec4(u * 2 - 1, v * 2 - 1, 1.0, 1.0)
        p = glm.vec3(w) / w.w
        d = glm.normalize(p - self.position)
        return np.array(self.position), np.array(d)
