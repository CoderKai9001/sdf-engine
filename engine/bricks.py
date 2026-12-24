"""Sparse distance cache: brick map + brick atlas, built incrementally on the GPU.

PLAN.md phase 4 (+ the region-based incremental rebuild part of phase 5).

Per rebuild:   classify (per dirty region) -> alloc args -> alloc (indirect) -> fill (indirect)
"""
from __future__ import annotations

from dataclasses import dataclass

import moderngl
import numpy as np

from .gpu import Program

EMPTY_OUTSIDE = 0xFFFFFFFF
EMPTY_INSIDE = 0xFFFFFFFE
BRICK_CELLS = 7
ATLAS_BRICKS = 64
ATLAS_TEXELS = ATLAS_BRICKS * 8
NUM_SLOTS = ATLAS_BRICKS ** 3


@dataclass
class BrickConfig:
    cell_size: float = 0.05                 # h (world units between samples)
    dims: tuple = (128, 48, 128)            # brick-map size in bricks
    band_cells: float = 3.0                 # stored distance range in cells (+/-)
    origin: tuple | None = None             # default: centred on x/z, ground a few bricks up

    @property
    def brick_size(self) -> float:
        return self.cell_size * BRICK_CELLS

    @property
    def band(self) -> float:
        return self.band_cells * self.cell_size

    def resolved_origin(self) -> np.ndarray:
        if self.origin is not None:
            return np.asarray(self.origin, dtype=np.float64)
        B = self.brick_size
        dx, dy, dz = self.dims
        return np.array([-dx * B / 2, -12 * B, -dz * B / 2])


class BrickWorld:
    def __init__(self, ctx: moderngl.Context, cfg: BrickConfig, max_edits: int):
        self.ctx = ctx
        self.cfg = cfg
        self.origin = cfg.resolved_origin()
        self.dims = np.array(cfg.dims, dtype=np.int64)
        n_cells = int(np.prod(self.dims))

        self.atlas = ctx.texture3d((ATLAS_TEXELS,) * 3, 1, dtype="f1")
        self.atlas.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.atlas.repeat_x = self.atlas.repeat_y = self.atlas.repeat_z = False

        self.brick_map = ctx.buffer(np.full(n_cells, EMPTY_OUTSIDE, np.uint32).tobytes())
        free = np.zeros(4 + NUM_SLOTS, np.uint32)
        free[0] = NUM_SLOTS
        free[4:] = np.arange(NUM_SLOTS - 1, -1, -1, dtype=np.uint32)  # pop slot 0 first
        self.free_list = ctx.buffer(free.tobytes())
        self.jobs = ctx.buffer(reserve=16 + NUM_SLOTS * 8)
        self.alloc_list = ctx.buffer(reserve=16 + NUM_SLOTS * 4)
        self.stats_buf = ctx.buffer(reserve=16)
        self.slot_stamp = ctx.buffer(np.full(NUM_SLOTS, 0xFFFFFFFF, np.uint32).tobytes())
        self.frame = 0

        defines = {"MAX_EDITS": max_edits}
        self.classify = Program(ctx, compute="brick_classify.comp", defines=defines)
        self.alloc_args = Program(ctx, compute="brick_alloc_args.comp", defines=defines)
        self.alloc = Program(ctx, compute="brick_alloc.comp", defines=defines)
        self.fill = Program(ctx, compute="brick_fill.comp", defines=defines)
        self.programs = [self.classify, self.alloc_args, self.alloc, self.fill]

        self.stats = {"used": 0, "overflow": 0, "filled": 0, "freed": 0, "allocated": 0}
        self.last_filled = 0

    # ------------------------------------------------------------------ uniforms
    def set_world_uniforms(self, prog: Program):
        prog.set("uMapOrigin", tuple(map(float, self.origin)))
        prog.set("uMapDims", tuple(map(int, self.dims)))
        prog.set("uCellSize", float(self.cfg.cell_size))
        prog.set("uBand", float(self.cfg.band))
        prog.set("uFrame", self.frame)

    def bind(self, edit_buf, bounds_buf):
        edit_buf.bind_to_storage_buffer(0)
        bounds_buf.bind_to_storage_buffer(1)
        self.brick_map.bind_to_storage_buffer(2)
        self.free_list.bind_to_storage_buffer(3)
        self.jobs.bind_to_storage_buffer(4)
        self.alloc_list.bind_to_storage_buffer(5)
        self.stats_buf.bind_to_storage_buffer(6)
        self.slot_stamp.bind_to_storage_buffer(7)

    # ------------------------------------------------------------------ regions
    def aabb_to_region(self, lo, hi):
        """World AABB -> brick-map cell range [rmin, rmax) (clamped), or None."""
        B = self.cfg.brick_size
        pad = self.cfg.band
        rmin = np.floor((np.asarray(lo) - pad - self.origin) / B).astype(np.int64)
        rmax = np.floor((np.asarray(hi) + pad - self.origin) / B).astype(np.int64) + 1
        rmin = np.clip(rmin, 0, self.dims)
        rmax = np.clip(rmax, 0, self.dims)
        if np.any(rmax <= rmin):
            return None
        return rmin, rmax

    def full_region(self):
        return np.zeros(3, np.int64), self.dims.copy()

    @staticmethod
    def merge_regions(regions, max_regions=16):
        """Make regions disjoint (a cell classified twice would be allocated twice)."""
        regs = [(a.copy(), b.copy()) for a, b in regions]
        merged = True
        while merged:
            merged = False
            out = []
            while regs:
                a0, a1 = regs.pop()
                i = 0
                while i < len(regs):
                    b0, b1 = regs[i]
                    if np.all(a0 < b1) and np.all(b0 < a1):
                        a0, a1 = np.minimum(a0, b0), np.maximum(a1, b1)
                        regs.pop(i)
                        merged = True
                    else:
                        i += 1
                out.append((a0, a1))
            regs = out
        if len(regs) > max_regions:
            lo = np.min([r[0] for r in regs], axis=0)
            hi = np.max([r[1] for r in regs], axis=0)
            regs = [(lo, hi)]
        return regs

    # ------------------------------------------------------------------ rebuild
    def rebuild(self, regions, edit_buf, bounds_buf, edit_count: int, ground: float):
        self.frame += 1
        regions = self.merge_regions([r for r in regions if r is not None])
        if not regions:
            self.last_filled = 0
            return
        ctx = self.ctx
        self.jobs.write(np.array([0, 1, 1, 0], np.uint32).tobytes())
        self.alloc_list.write(np.array([0, 0, 1, 1], np.uint32).tobytes())
        self.stats_buf.write(np.zeros(4, np.uint32).tobytes())
        self.bind(edit_buf, bounds_buf)
        for p in self.programs:
            self.set_world_uniforms(p)
            p.set("uEditCount", edit_count)
            p.set("uGround", float(ground))

        for rmin, rmax in regions:
            size = rmax - rmin
            self.classify.set("uRegionMin", tuple(map(int, rmin)))
            self.classify.set("uRegionMax", tuple(map(int, rmax)))
            self.classify.prog.run(*[int(-(-s // 4)) for s in size])
        ctx.memory_barrier()
        self.alloc_args.prog.run(1)
        ctx.memory_barrier()
        self.alloc.prog.run_indirect(self.alloc_list, offset=4)
        ctx.memory_barrier()
        self.atlas.bind_to_image(0, read=False, write=True)
        self.fill.prog.run_indirect(self.jobs, offset=0)
        ctx.memory_barrier()

    def read_stats(self):
        """Small synchronous readback (call occasionally, not every frame)."""
        top = int(np.frombuffer(self.free_list.read(4), np.int32)[0])
        s = np.frombuffer(self.stats_buf.read(), np.uint32)
        self.stats.update(used=NUM_SLOTS - top, overflow=int(s[0]), filled=int(s[1]),
                          freed=int(s[2]), allocated=int(s[3]))
        return self.stats

    def poll_reload(self) -> bool:
        return any([p.poll_reload() for p in self.programs])

    def memory_mib(self) -> float:
        total = (ATLAS_TEXELS ** 3 + self.brick_map.size + self.free_list.size + self.jobs.size
                 + self.alloc_list.size)
        return total / 2 ** 20
