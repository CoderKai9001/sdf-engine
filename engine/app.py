"""Interactive SDF editor (PLAN.md phases 0 + 1).

Controls
  RMB drag            look around          WASD / Q E    move / down up (Shift = fast)
  LMB on shape        select + drag        LMB on sky    deselect
  wheel (selected)    scale                Shift+wheel   smooth radius
  1..5                spawn sphere/box/capsule/torus/cylinder at crosshair
  Tab                 cycle op of selected (union / subtract / intersect)
  R                   rotate selected 15 deg about Y
  M                   cycle material of selected
  X / Delete          delete selected
  F1                  cycle debug view (lit / step heatmap / normals / brick colours)
  F4                  toggle renderer (sparse bricks / brute-force reference)
  G                   toggle soft shadows
  F2 / F3             internal resolution down / up
  Esc                 quit
"""
from __future__ import annotations

import math
import os
import time

import glm
import moderngl
import moderngl_window as mglw
import numpy as np

from . import sdf_ref
from .camera import FlyCamera
from .edits import EDIT_DTYPE, Edit, Op, Shape, pack_edits, quat_from_axis_angle, quat_mul
from .bricks import NUM_SLOTS, BrickConfig, BrickWorld
from .gpu import GpuTimers, Program

# imgui_bundle is imported lazily (see _init_imgui): its wheel bundles an older,
# X11-only GLFW whose symbols win if it is loaded before our window initialises GLFW.
imgui = None

DEBUG_MODES = ["lit", "step heatmap", "normals", "brick colours", "regenerated bricks"]
RENDERERS = ["bricks", "reference"]
RES_SCALES = [0.25, 0.33, 0.5, 0.67, 0.75, 1.0]
MAX_EDITS = 4096


def default_scene() -> list[Edit]:
    return [
        Edit(Shape.BOX, Op.UNION, (0, 0.5, 0), params=(1.0, 0.5, 1.0, 0.05), material=0),
        Edit(Shape.SPHERE, Op.UNION, (0, 1.2, 0), params=(0.6,), smooth=0.3, material=1),
        Edit(Shape.CYLINDER, Op.SUBTRACT, (0.6, 0.6, 0.6), params=(0.3, 1.0), smooth=0.05),
        Edit(Shape.TORUS, Op.UNION, (-2.5, 0.25, 0.5), params=(0.6, 0.2), smooth=0.25, material=2),
        Edit(Shape.CAPSULE, Op.UNION, (2.5, 0.9, -0.5), params=(0.6, 0.3), smooth=0.4, material=3),
        Edit(Shape.SPHERE, Op.SUBTRACT, (0, 0, 3), params=(1.2,), smooth=0.3),   # crater
        Edit(Shape.BOX, Op.UNION, (-1.0, 0.5, -2.5), params=(0.4, 0.4, 0.4, 0.02),
             rotation=quat_from_axis_angle((0, 1, 0), 0.6), material=6),
    ]


class SdfApp(mglw.WindowConfig):
    gl_version = (4, 6)
    title = "SDF Engine - reference ray marcher"
    window_size = (1600, 900)
    aspect_ratio = None
    resizable = True
    vsync = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        ctx: moderngl.Context = self.ctx
        print(f"[gl] {ctx.info['GL_RENDERER']} | {ctx.info['GL_VERSION']}")

        self.camera = FlyCamera(position=(0.0, 2.5, 7.0))
        if os.environ.get("SDF_CAM"):           # "x,y,z,yaw,pitch"
            x, y, z, yaw, pitch = map(float, os.environ["SDF_CAM"].split(","))
            self.camera = FlyCamera(position=(x, y, z), yaw=yaw, pitch=pitch)
        self.timers = GpuTimers(ctx)
        self.keys_down: set[str] = set()
        self.shift = False
        self.looking = False

        defines = {"MAX_EDITS": MAX_EDITS}
        self.renderers = {
            "bricks": Program(ctx, vertex="fullscreen.vert", fragment="raymarch_bricks.frag",
                              defines=defines),
            "reference": Program(ctx, vertex="fullscreen.vert", fragment="raymarch_ref.frag"),
        }
        self.renderer = os.environ.get("SDF_RENDERER", "bricks")
        self.blit = Program(ctx, vertex="fullscreen.vert", fragment="blit.frag")
        self._vaos = {}

        self.edit_buf = ctx.buffer(reserve=MAX_EDITS * 96, dynamic=True)
        self.bounds_buf = ctx.buffer(reserve=MAX_EDITS * 32, dynamic=True)
        self.bricks = BrickWorld(ctx, BrickConfig(), MAX_EDITS)
        self._prev_records: dict[int, tuple] = {}   # id(edit) -> (lo, hi, packed bytes)
        self._pending_regions = [self.bricks.full_region()]
        self.edits: list[Edit] = default_scene()
        if os.environ.get("SDF_STRESS"):
            self._add_random(int(os.environ["SDF_STRESS"]))
        self.packed = pack_edits(self.edits)
        self.dirty = True
        self._stats_timer = 0.0
        self.selected: int | None = None
        self.drag = None             # (depth t, offset vec3) while dragging
        self.spawn_op = Op.UNION
        self.spawn_smooth = 0.15

        self.ground = 0.0
        self.debug_mode = 0
        self.shadows = True
        self.max_steps = 160      # reference: sphere-trace steps
        self.max_cells = 400      # bricks: brick-map cells visited per ray
        self.res_idx = RES_SCALES.index(0.5)
        self.target = None
        self.sun_dir = glm.normalize(glm.vec3(0.6, 0.8, 0.35))
        self._frame_ms = 16.0
        self._last = time.perf_counter()

        # Automation: SDF_SCREENSHOT=out.png [SDF_FRAMES=60] [SDF_VIEW=0..2] saves a frame and exits.
        self._shot = os.environ.get("SDF_SCREENSHOT")
        self._shot_frames = int(os.environ.get("SDF_FRAMES", "60"))
        self.debug_mode = int(os.environ.get("SDF_VIEW", "0"))
        self._frame_no = 0
        self._animate = os.environ.get("SDF_ANIMATE") == "1"
        self.imgui = None if self._shot else self._init_imgui()
        self._resize_target()

    def _init_imgui(self):
        global imgui
        try:
            from imgui_bundle import imgui as _imgui
            from moderngl_window.integrations.imgui_bundle import ModernglWindowRenderer
        except Exception as exc:  # optional dependency
            print(f"[ui] imgui unavailable ({exc}); stats shown in window title")
            return None
        imgui = _imgui
        imgui.create_context()
        return ModernglWindowRenderer(self.wnd)

    # ------------------------------------------------------------------ resources
    def _resize_target(self):
        w, h = self.wnd.buffer_size
        s = RES_SCALES[self.res_idx]
        size = (max(1, int(w * s)), max(1, int(h * s)))
        if self.target is not None and self.target[0].size == size:
            return
        if self.target is not None:
            self.target[0].release()
            self.target[1].release()
        tex = self.ctx.texture(size, 4, dtype="f1")
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        fbo = self.ctx.framebuffer(color_attachments=[tex])
        self.target = (tex, fbo)
        self.camera.aspect = w / max(h, 1)

    def _vao(self, prog: Program):
        key = (id(prog), prog.version)
        if key not in self._vaos:
            self._vaos[key] = self.ctx.vertex_array(prog.prog, [])
        return self._vaos[key]

    def _upload_edits(self):
        """Upload edits + bounds and turn every changed edit into dirty brick regions."""
        if not self.dirty:
            return
        n = len(self.edits)
        recs = [e.cached() for e in self.edits]
        self.packed = np.frombuffer(b"".join(r[0] for r in recs), dtype=EDIT_DTYPE) if n else pack_edits([])
        bounds = np.zeros((max(n, 1), 2, 4), np.float32)
        if n:
            bounds[:n, 0, :3] = np.array([r[1] for r in recs])
            bounds[:n, 1, :3] = np.array([r[2] for r in recs])
        current = {id(e): (r[1], r[2], r[0]) for e, r in zip(self.edits, recs)}
        if len(self.packed):
            self.edit_buf.write(self.packed.tobytes())
            self.bounds_buf.write(bounds[: len(self.edits)].tobytes())
        # Diff against last upload: changed/added/removed edits dirty old and new bounds.
        for key in current.keys() | self._prev_records.keys():
            old, new = self._prev_records.get(key), current.get(key)
            if old is not None and new is not None and old[2] == new[2]:
                continue
            for rec in (old, new):
                if rec is not None:
                    self._pending_regions.append(self.bricks.aabb_to_region(rec[0], rec[1]))
        self._prev_records = current
        self.dirty = False

    def _update_bricks(self):
        if not self._pending_regions:
            self.bricks.last_filled = 0
            return
        with self.timers.scope("brick rebuild"):
            self.bricks.rebuild(self._pending_regions, self.edit_buf, self.bounds_buf,
                                len(self.edits), self.ground)
        self._pending_regions = []
        self._stats_timer = 0.0   # refresh stats soon after a rebuild

    # ------------------------------------------------------------------ frame
    def on_render(self, t: float, frame_time: float):
        now = time.perf_counter()
        dt = min(now - self._last, 0.1)
        self._last = now
        self._frame_ms = self._frame_ms * 0.95 + dt * 1e3 * 0.05

        rm = self.renderers[self.renderer]
        rm.poll_reload()
        self.blit.poll_reload()
        if self.bricks.poll_reload():           # brick shaders changed: rebuild everything
            self._pending_regions.append(self.bricks.full_region())

        self.camera.move(self.keys_down, dt, self.shift)
        if self._animate and len(self.edits) > 1:   # benchmark: orbit edit #1
            a = self._frame_no * 0.03
            self.edits[1].position = np.array([1.5 * math.cos(a), 1.2, 1.5 * math.sin(a)])
            self.dirty = True
        self._upload_edits()
        self._update_bricks()
        self._stats_timer -= dt
        if self._stats_timer <= 0.0:
            self.bricks.read_stats()
            self._stats_timer = 0.5

        tex, fbo = self.target
        fbo.use()
        rm.set("uInvViewProj", self.camera.inv_view_proj())
        rm.set("uCamPos", self.camera.position)
        rm.set("uSunDir", self.sun_dir)
        rm.set("uDebugMode", self.debug_mode)
        rm.set("uEditCount", len(self.edits))
        rm.set("uGround", self.ground)
        rm.set("uSelected", -1 if self.selected is None else self.selected)
        rm.set("uShadows", self.shadows)
        rm.set("uMaxSteps", self.max_cells if self.renderer == "bricks" else self.max_steps)
        self.edit_buf.bind_to_storage_buffer(0)
        self.bounds_buf.bind_to_storage_buffer(1)
        self.bricks.brick_map.bind_to_storage_buffer(2)
        self.bricks.slot_stamp.bind_to_storage_buffer(7)
        self.bricks.set_world_uniforms(rm)
        self.bricks.atlas.use(1)
        rm.set("uAtlasTex", 1)
        with self.timers.scope("raymarch"):
            self._vao(rm).render(moderngl.TRIANGLES, vertices=3)

        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, *self.wnd.buffer_size)
        tex.use(0)
        self.blit.set("uTex", 0)
        self._vao(self.blit).render(moderngl.TRIANGLES, vertices=3)

        if self.imgui:
            self._draw_ui()
        else:
            self._title_stats()
        self._frame_no += 1
        if self._shot and self._frame_no == self._shot_frames:
            self._save_screenshot(self._shot)
            self.wnd.close()

    def _save_screenshot(self, path):
        from PIL import Image
        w, h = self.wnd.buffer_size
        data = self.ctx.screen.read(viewport=(0, 0, w, h), components=3)
        Image.frombytes("RGB", (w, h), data).transpose(Image.FLIP_TOP_BOTTOM).save(path)
        print(f"[shot] {path}  frame {self._frame_ms:.2f} ms  "
              + "  ".join(f"{k} {v:.2f} ms" for k, v in self.timers.ms.items()), flush=True)

    def _title_stats(self):
        if int(time.monotonic() * 2) % 2 == 0:
            return
        self.wnd.title = (f"SDF Engine | {self._frame_ms:.1f} ms | GPU raymarch "
                          f"{self.timers.ms.get('raymarch', 0):.2f} ms | {len(self.edits)} edits | "
                          f"{DEBUG_MODES[self.debug_mode]} | {self.renderer} | bricks {self.bricks.stats['used']}")

    # ------------------------------------------------------------------ UI
    def _draw_ui(self):
        imgui.new_frame()
        imgui.set_next_window_pos((10, 10), imgui.Cond_.once)
        imgui.set_next_window_size((340, 0), imgui.Cond_.once)
        imgui.begin("SDF engine")
        imgui.text(f"frame {self._frame_ms:5.1f} ms   raymarch GPU {self.timers.ms.get('raymarch', 0):5.2f} ms")
        tex = self.target[0]
        imgui.text(f"internal res {tex.width}x{tex.height}  edits {len(self.edits)}")
        imgui.text(f"brick rebuild GPU {self.timers.ms.get('brick rebuild', 0):5.2f} ms")
        st = self.bricks.stats
        imgui.text(f"bricks used {st['used']:,} / {NUM_SLOTS:,}  overflow {st['overflow']}")
        imgui.text(f"last rebuild: filled {st['filled']:,} new {st['allocated']:,} freed {st['freed']:,}")
        imgui.text(f"cache memory {self.bricks.memory_mib():.0f} MiB")
        for prog in [*self.renderers.values(), self.blit, *self.bricks.programs]:
            if prog.error:
                imgui.text_colored((1, 0.3, 0.3, 1), "shader error (see console)")
                break
        c, r = imgui.combo("renderer (F4)", RENDERERS.index(self.renderer), RENDERERS)
        if c:
            self.renderer = RENDERERS[r]
        if imgui.button("rebuild all bricks"):
            self._pending_regions.append(self.bricks.full_region())
        _, self.debug_mode = imgui.combo("view", self.debug_mode, DEBUG_MODES)
        _, self.shadows = imgui.checkbox("soft shadows", self.shadows)
        changed, self.res_idx = imgui.slider_int("res scale idx", self.res_idx, 0, len(RES_SCALES) - 1)
        if changed:
            self._resize_target()
        if self.renderer == "bricks":
            _, self.max_cells = imgui.slider_int("max cells", self.max_cells, 16, 1024)
        else:
            _, self.max_steps = imgui.slider_int("max steps", self.max_steps, 16, 512)
        _, self.camera.speed = imgui.slider_float("cam speed", self.camera.speed, 0.5, 50.0)

        imgui.separator_text("spawn (keys 1-5)")
        _, op = imgui.combo("spawn op", int(self.spawn_op), [o.name.lower() for o in Op])
        self.spawn_op = Op(op)
        _, self.spawn_smooth = imgui.slider_float("spawn smooth", self.spawn_smooth, 0.0, 1.0)
        if imgui.button("stress: +100 random spheres"):
            self._add_random(100)
        imgui.same_line()
        if imgui.button("reset scene"):
            self.edits = default_scene()
            self.selected = None
            self.dirty = True

        if self.selected is not None:
            e = self.edits[self.selected]
            imgui.separator_text(f"edit #{self.selected}: {Shape(e.shape).name.lower()}")
            ch = False
            c, op = imgui.combo("op", int(e.op), [o.name.lower() for o in Op]); ch |= c; e.op = Op(op)
            c, pos = imgui.drag_float3("position", list(map(float, e.position)), 0.01); ch |= c
            e.position = np.array(pos)
            c, e.scale = imgui.drag_float("scale", e.scale, 0.01, 0.05, 50.0); ch |= c
            c, e.smooth = imgui.slider_float("smooth k", e.smooth, 0.0, 1.0); ch |= c
            c, prm = imgui.drag_float4("params", list(e.params), 0.01, 0.0, 20.0); ch |= c
            e.params = tuple(prm)
            c, e.material = imgui.slider_int("material", e.material, 0, 7); ch |= c
            if ch:
                self.dirty = True
        imgui.end()
        imgui.render()
        self.imgui.render(imgui.get_draw_data())

    def _ui_wants_mouse(self) -> bool:
        return bool(self.imgui) and imgui.get_io().want_capture_mouse

    def _ui_wants_keyboard(self) -> bool:
        return bool(self.imgui) and imgui.get_io().want_capture_keyboard

    # ------------------------------------------------------------------ editing
    def _mouse_ray(self, x, y):
        w, h = self.wnd.size
        return self.camera.ray(x / w, 1.0 - y / h)

    def _crosshair_point(self):
        ro, rd = self.camera.ray(0.5, 0.5)
        t = sdf_ref.raymarch(self.packed, ro, rd, self.ground, max_dist=60.0)
        return ro + rd * (t if t is not None else 4.0)

    def _spawn(self, shape: Shape):
        p = self._crosshair_point()
        self.edits.append(Edit(shape, self.spawn_op, p, smooth=self.spawn_smooth,
                               material=len(self.edits) % 8))
        self.selected = len(self.edits) - 1
        self.dirty = True

    def _add_random(self, n):
        rng = np.random.default_rng(len(self.edits))
        for _ in range(n):
            p = rng.uniform((-20, -0.5, -20), (20, 3, 20))
            self.edits.append(Edit(Shape.SPHERE, Op.UNION, p, params=(rng.uniform(0.2, 0.8),),
                                   smooth=0.2, material=int(rng.integers(0, 8))))
        self.dirty = True

    # ------------------------------------------------------------------ input
    def _key_name(self, key) -> str | None:
        k = self.wnd.keys
        table = {k.W: "w", k.A: "a", k.S: "s", k.D: "d", k.Q: "q", k.E: "e"}
        return table.get(key)

    def on_key_event(self, key, action, modifiers):
        if self.imgui:
            self.imgui.key_event(key, action, modifiers)
        k = self.wnd.keys
        self.shift = bool(modifiers.shift)
        name = self._key_name(key)
        if action == k.ACTION_RELEASE:
            if name:
                self.keys_down.discard(name)
            return
        if action != k.ACTION_PRESS or self._ui_wants_keyboard():
            return
        if name:
            self.keys_down.add(name)
        shapes = {k.NUMBER_1: Shape.SPHERE, k.NUMBER_2: Shape.BOX, k.NUMBER_3: Shape.CAPSULE,
                  k.NUMBER_4: Shape.TORUS, k.NUMBER_5: Shape.CYLINDER}
        if key in shapes:
            self._spawn(shapes[key])
        elif key == k.ESCAPE:
            self.wnd.close()
        elif key == k.F1:
            self.debug_mode = (self.debug_mode + 1) % len(DEBUG_MODES)
        elif key == k.G:
            self.shadows = not self.shadows
        elif key == k.F4:
            self.renderer = RENDERERS[(RENDERERS.index(self.renderer) + 1) % len(RENDERERS)]
        elif key == k.F2:
            self.res_idx = max(0, self.res_idx - 1); self._resize_target()
        elif key == k.F3:
            self.res_idx = min(len(RES_SCALES) - 1, self.res_idx + 1); self._resize_target()
        elif self.selected is not None:
            e = self.edits[self.selected]
            if key == k.TAB:
                e.op = Op((int(e.op) + 1) % len(Op))
            elif key == k.R:
                e.rotation = quat_mul(quat_from_axis_angle((0, 1, 0), math.radians(15)), e.rotation)
            elif key == k.M:
                e.material = (e.material + 1) % 8
            elif key in (k.X, k.DELETE):
                self.edits.pop(self.selected)
                self.selected = None
            self.dirty = True

    def on_mouse_position_event(self, x, y, dx, dy):
        if self.imgui:
            self.imgui.mouse_position_event(x, y, dx, dy)

    def on_mouse_drag_event(self, x, y, dx, dy):
        if self.imgui:
            self.imgui.mouse_drag_event(x, y, dx, dy)
        if self.looking:
            self.camera.look(dx, dy)
        elif self.drag is not None and self.selected is not None:
            t, offset = self.drag
            ro, rd = self._mouse_ray(x, y)
            self.edits[self.selected].position = ro + rd * t + offset
            self.dirty = True

    def on_mouse_press_event(self, x, y, button):
        if self.imgui:
            self.imgui.mouse_press_event(x, y, button)
        if self._ui_wants_mouse():
            return
        if button == 2:
            self.looking = True
        elif button == 1:
            ro, rd = self._mouse_ray(x, y)
            t = sdf_ref.raymarch(self.packed, ro, rd, self.ground)
            self.selected = None
            self.drag = None
            if t is not None:
                hit = ro + rd * t
                idx = sdf_ref.pick_edit(self.packed, hit)
                if idx is not None:
                    self.selected = idx
                    self.drag = (t, self.edits[idx].position - hit)

    def on_mouse_release_event(self, x, y, button):
        if self.imgui:
            self.imgui.mouse_release_event(x, y, button)
        if button == 2:
            self.looking = False
        elif button == 1:
            self.drag = None

    def on_mouse_scroll_event(self, x_offset, y_offset):
        if self.imgui:
            self.imgui.mouse_scroll_event(x_offset, y_offset)
        if self._ui_wants_mouse() or self.selected is None:
            return
        e = self.edits[self.selected]
        if self.shift:
            e.smooth = float(np.clip(e.smooth + 0.03 * y_offset, 0.0, 2.0))
        else:
            e.scale = float(np.clip(e.scale * (1.1 ** y_offset), 0.05, 50.0))
        self.dirty = True

    def on_unicode_char_entered(self, char):
        if self.imgui:
            self.imgui.unicode_char_entered(char)

    def on_resize(self, width, height):
        if self.imgui:
            self.imgui.resize(width, height)
        self._resize_target()


def main():
    mglw.run_window_config(SdfApp, args=["--window", "glfw"])


if __name__ == "__main__":
    main()
