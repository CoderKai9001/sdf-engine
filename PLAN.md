# Dynamic SDF Engine — Replication Plan (Python + ModernGL)

> Source: **"I'm making a game engine based on dynamic signed distance fields (SDFs)"** by Mike Turitzin
> (https://www.youtube.com/watch?v=il-TXbn5iMA, published 2026-01-06, 19 min).
> This plan is built from the video's transcript, chapter list and linked references. He has not released
> any code, so everything below is a reconstruction of the architecture he describes, with Python/ModernGL
> choices added.

---

## Progress log

| Date | Phase | Status | Notes |
|---|---|---|---|
| 2026-11-19 | 0 env + skeleton | done | `flake.nix` dev shell, smoke test PASS on radeonsi (GL 4.6; 512³ r8 compute fill 6.4 ms; indirect dispatch OK). Fly camera, imgui, GPU timers, shader hot-reload, `#include`. |
| 2026-11-19 | 1 reference ray marcher | done | Brute-force fold over all edits; picking/dragging via the numpy reference SDF (`engine/sdf_ref.py`); GPU/CPU parity test passes. 7 edits: 5.8 ms at half res. 2000 edits: under 1 fps (the "performance wall"). |
| 2026-11-19 | 2 2D prototype | skipped | optional |
| 2026-11-19 | 3 dense grid | skipped | covered by phase 4 |
| 2026-11-19 | 4 sparse bricks | done | Single-level brick map (128×48×128 bricks, h = 5 cm, 45 m wide) + 512³ R8 atlas; GPU classify → alloc → fill using indirect dispatch; free-slot stack; regenerated-bricks and brick-colour debug views. 7 edits: 2.9 ms raymarch. 2000 edits: 10 ms raymarch, ~1 ms incremental rebuild. |
| 2026-11-19 | 5 incremental updates | partial | Dirty-region rebuild from old/new edit AABBs is done; per-brick culling uses an order-preserving shared-memory bitmask (linear scan, no BVH yet). Still to do: BVH (classify and per-pixel material still scan all edits), CPU raycast through the BVH, per-frame rebuild budget. |

Known issues: material blends only track two ids, so complex smooth blends show seams (phase 7 material atlas); the world ends at the brick-map edge (phase 6); hard shadows.

### Implementation notes (lessons learned so far)
- **imgui-bundle must be < 1.92** for the moderngl-window 3.1.1 integration (the font-atlas API changed). Import it only **after** the GLFW window exists: its wheel bundles an X11-only GLFW whose symbols otherwise take precedence and break Wayland.
- The wheel also needs `libstdc++` and several X11 libraries on `LD_LIBRARY_PATH` (handled in `flake.nix`).
- pyglm matrices iterate by column, so upload them with `uniform.write(m.to_bytes())` (`Program.set` does this).
- The material lookup at a cached hit point must pad edit AABBs by the band, because the cached surface can sit just outside an edit's tight bounds.
- Python per-edit packing dominated frame time at 2000 edits (100 ms). Edits now cache their packed record and AABB and invalidate on attribute assignment, so always assign fields (`e.position = ...`) instead of mutating them in place.

## 0. TL;DR

| Question | Answer |
|---|---|
| **Is it possible in ModernGL / Python?** | **Yes, for the rendering and world-editing core.** Everything he describes runs on the GPU (compute shaders, 3D textures, image load/store, SSBOs, atomics, indirect dispatch), and ModernGL 5.12 exposes all of it. Python only orchestrates: it uploads edits, records dirty regions and issues dispatches. |
| **What is hard in Python?** | **CPU-heavy parts:** the BVH, multithreaded marching cubes for physics, and Jolt physics. Python's GIL rules out the "many CPU threads" approach he uses. The workaround is to keep those jobs on the GPU, use `numba` for the CPU parts, and use PyBullet (or a custom SDF-based collider) instead of Jolt. |
| **Can your hardware run it?** | **Yes.** Radeon 780M (RDNA3 iGPU) with OpenGL **4.6 core** on Mesa 26.1.8 / radeonsi. That's enough for every feature. Expect lower resolution and draw distance than in the video, which almost certainly ran on a discrete GPU. Plan for 1080p at about 30–60 fps, or render at a lower internal resolution and upscale. |
| **What must you install?** | Nothing system-wide. Use a Nix dev shell (§3) with Python 3.13, moderngl, moderngl-window, glfw, numpy, pyglm, numba, imgui-bundle, scikit-image and pybullet, plus some debug tools (mesa-demos, renderdoc, glslang, nvtop). |

---

## 1. What the video's engine does (architecture summary)

Per-chapter breakdown of the techniques. These are the parts to replicate.

### 1.1 Scene = ordered list of "SDF edits" (3:09)
- An **edit** is a primitive shape (sphere, box, capsule, …) with a position, rotation and scale. It is applied with a boolean op: **union, subtraction or intersection**, either hard or **smooth** (smooth-min blending).
- The term "edits" comes from *Dreams* (PS4). Unlike Dreams, **every edit stays dynamic**: it can move, change or be removed at any time. This enables **non-destructive** changes: moving holes, temporary tunnels that close behind you.
- Edits can also **stamp a material** into the volume, so ore deposits appear when you dig. Surface painting is another kind of edit.

### 1.2 Why plain ray marching isn't enough (1:56)
- Shadertoy-style sphere tracing evaluates the whole scene function dozens of times per pixel. With dozens of overlapping edits at a point, this becomes far too slow.

### 1.3 Cache the distance field on a grid (4:15, 5:33)
- The scene SDF is evaluated **once per grid point**, not once per ray step.
- At render time the distance is reconstructed with **trilinear interpolation**: a single hardware texture fetch from a 3D texture.
- The cost is that sharp corners "wobble" and round off at coarse resolution. This is the same trade-off as Valve's 2007 SDF font paper.
- Trilinear interpolation inside a cell can still represent curved surfaces with non-trivial topology (NVIDIA, Söderlund et al. 2022).

### 1.4 Quantize to 1 byte per sample (7:49)
- Each distance is stored as **one byte**, clamped to a narrow band around the surface. He uses about half a cell diagonal. Only the near-surface region matters.
- Even so, a dense 1024³ grid would take 1 GiB. That is why the grid has to be sparse.

### 1.5 Sparse storage: brick map + brick atlas (8:43, 9:16)
- Only **cells that contain the surface** get data: their corners have mixed signs.
- **Brick map**: a dense 3D grid of *pointers*. Each entry is empty-outside, empty-inside, or the index of a brick.
- **Brick**: an **8×8×8** block of cached distances. The size is borrowed from Dreams.
- **Brick atlas**: one large 3D texture that holds every allocated brick.
- The pointer grid is tiny compared with the atlas.

### 1.6 No triangle mesh for rendering (10:34)
- The world is rendered directly from the bricks. Meshing (marching cubes or dual contouring) costs more to *regenerate* at a given fidelity, and fast regeneration is the main goal.

### 1.7 Vast worlds: geometry clipmaps (11:09–12:58)
- The engine uses **nested brick-map levels centred on the player**. Each level covers twice the extent of the previous one, at half the resolution. The on-screen brick size stays roughly constant.
- His numbers: about a 2.5 km draw distance with ~20 M brick-map cells in total, versus ~200 T cells at full resolution everywhere.

### 1.8 Incremental updates (12:58)
- All edits are stored in an **AABB tree (BVH)** that both CPU and GPU use. It serves three purposes:
  1. **culling**: which edits affect this brick?
  2. **raycasts**: exact intersection tests for gameplay
  3. **invalidation**: when an edit moves, only the bricks that overlap its old and new bounds get regenerated
- Most of the world is reused from one frame to the next. He admits this is "not technically mathematically correct", because smooth blends and subtraction can affect distances outside the AABB. It works well enough in practice.

### 1.9 Physics (14:29)
- He uses **Jolt Physics**. A **low-resolution marching-cubes collision mesh** is built in chunks on **multiple CPU threads** and fed into Jolt.
- Any edit can be made a dynamic rigid body. The collision mesh is regenerated as the world changes (tunnel gun, moving holes).

### 1.10 Terrain (15:40)
- Terrain is fully 3D, not a heightfield. It's built from octaves of noise added as SDF layers, following Inigo Quilez's **"fBM detail in SDFs"** technique. It is treated as a special-cased edit for speed.

### 1.11 Debug visualizations (throughout)
- Brick colours, clipmap level colours, regenerated-bricks-this-frame, the BVH tree and raycast candidates. **Build these early.** He credits them heavily, and they will save you days.

### Reference reading (from his description)
1. Sebastian Lague: *Coding Adventure: Ray Marching*: https://www.youtube.com/watch?v=Cp5WWtMoeKg
2. Inigo Quilez's articles: https://iquilezles.org/articles/ (especially *distfunctions*, *smin*, *fbmsdf*, *normalsSDF*)
3. paniq: *SDF Tracing Visualization*: https://www.shadertoy.com/view/lslXD8
4. Chris Green (Valve, 2007): *Improved Alpha-Tested Magnification…*: https://steamcdn-a.akamaihd.net/apps/valve/2007/SIGGRAPH2007_AlphaTestedMagnification.pdf
5. Söderlund et al. (NVIDIA, 2022): *Ray Tracing of SDF Grids*: https://jcgt.org/published/0011/03/06/paper-lowres.pdf
6. Losasso & Hoppe (2004): *Geometry Clipmaps*: https://hhoppe.com/geomclipmap.pdf
7. Jolt Physics: https://github.com/jrouwe/JoltPhysics

Additional useful references:
- Alex Evans (Media Molecule): *Learning from Failure* (SIGGRAPH 2015), the Dreams rendering talk
- Karras 2012: *Maximizing Parallelism in the Construction of BVHs* (LBVH on the GPU)
- Amanatides & Woo: *A Fast Voxel Traversal Algorithm* (3D DDA through the brick map)

---

## 2. Your hardware

Probed on this machine on 2026-11-18:

| Component | Detail | Implication |
|---|---|---|
| CPU | AMD Ryzen 7 250 (Zen 4, 8 cores / 16 threads, up to ~5.1 GHz boost) | Plenty for orchestration and numba-parallel CPU jobs |
| GPU | **AMD Radeon 780M** (integrated RDNA3, 12 CUs, PCI id `1002:1900`, Phoenix), `amdgpu` kernel driver | Handles compute shaders well. Memory bandwidth (shared DDR5) will be the bottleneck. |
| GL driver | **Mesa 26.1.8, radeonsi + ACO, OpenGL 4.6 Core, GLSL 4.60** | Every required feature is available: compute shaders, `imageLoad/Store` on 3D images, SSBOs, atomics, indirect dispatch, `GL_ARB_shader_ballot`/subgroups |
| Vulkan | RADV ICD installed (`radeon_icd`) | Not needed. A fallback if you ever move to wgpu or Vulkan. |
| "VRAM" | 2 GiB carve-out + ~6.6 GiB GTT (shared system RAM) | Budget about **1–1.5 GiB** of GPU resources in total. The design in §5 uses about 350 MiB. |
| RAM | 13 GiB usable, **no swap** | Watch memory use: a runaway allocation will trigger the OOM killer instead of swapping. Consider enabling zram. |
| OS / session | NixOS 26.05, **Wayland (niri)**, kernel 6.18 | Pip wheels with native code need Nix to supply the libraries (see §3). GLFW 3.4 runs natively on Wayland. RenderDoc needs XWayland. |
| Python | **not installed globally** | Installed through the Nix dev shell |

**Performance expectations on the 780M:**
- The 780M has roughly 1/4 to 1/6 the throughput of a mid-range discrete GPU, and its bandwidth is shared with the CPU.
- Render the ray-march pass at **reduced internal resolution** (e.g. 1280×720 or 960×540) and upscale. Add temporal reprojection later if needed.
- Keep brick regeneration budgeted, e.g. at most N thousand bricks per frame, and spread any excess over later frames.
- Plug in AC power and use the `performance` power profile when benchmarking. iGPU clocks swing a lot.

---

## 3. Tools to install (NixOS-specific)

### 3.1 Why plain `pip install moderngl` is awkward on NixOS
`moderngl` loads `libGL.so`/`libEGL.so` at runtime through `glcontext`, and `glfw` loads `libglfw.so`. On NixOS these libraries aren't in `/usr/lib`. The clean fix is a **Nix dev shell**: nixpkgs already packages every core dependency (versions checked against the current nixpkgs):

| Package | nixpkgs version | Purpose |
|---|---|---|
| python3 | 3.13.x | interpreter |
| python3Packages.moderngl | **5.12.0** | OpenGL 4.6 bindings (compute, 3D textures, SSBOs) |
| python3Packages.moderngl-window | **3.1.1** | window, input, camera, resource loading, imgui integration |
| python3Packages.glfw | | windowing backend (Wayland-native) |
| python3Packages.numpy | | CPU-side data and buffers |
| python3Packages.pyglm | | fast vector and matrix math |
| python3Packages.numba | | JIT for CPU-side BVH and marching cubes |
| python3Packages.scikit-image | | `measure.marching_cubes` for a quick collision-mesh prototype |
| python3Packages.pybullet | **3.2.7** | physics (Jolt substitute, §6.8) |
| imgui-bundle *(pip, in the venv)* | | debug UI with sliders and toggles (Dear ImGui) |

Developer and debug tools:

| Tool | nixpkgs attr | Purpose |
|---|---|---|
| `glxinfo`/`eglinfo` | `mesa-demos` | check the GL context and extensions |
| `glslangValidator` | `glslang` | lint shaders offline (catches errors before runtime) |
| RenderDoc | `renderdoc` | GPU frame capture. Run the app under XWayland (`xwayland-satellite` on niri) with the GLFW X11 platform. |
| `nvtop` / `radeontop` | `nvtopPackages.amd`, `radeontop` | live GPU utilisation and memory |
| `vulkaninfo` *(optional)* | `vulkan-tools` | only if you explore Vulkan or wgpu |
| `py-spy` | `py-spy` | profile the Python side |

### 3.2 Suggested `flake.nix`

```nix
{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      py = pkgs.python313.withPackages (ps: with ps; [
        moderngl moderngl-window glfw numpy pyglm numba
        scikit-image pybullet pillow pytest
      ]);
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ py pkgs.glfw pkgs.glslang pkgs.mesa-demos
                     pkgs.renderdoc pkgs.nvtopPackages.amd pkgs.py-spy pkgs.uv ];
        # let pip-installed wheels (imgui-bundle) find system GL/GLFW/Wayland libs
        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
          pkgs.libGL pkgs.glfw pkgs.wayland pkgs.libxkbcommon pkgs.libx11
        ] + ":/run/opengl-driver/lib";
        shellHook = ''
          [ -d .venv ] || python -m venv --system-site-packages .venv
          source .venv/bin/activate
          pip install -q imgui-bundle 2>/dev/null || true
        '';
      };
    };
}
```

Start it with `nix develop` (or add a `.envrc` with `use flake` and use `direnv`). The first thing to run is a **"hello compute" smoke test**: create a standalone `moderngl` context, print `ctx.info["GL_RENDERER"]` and `ctx.version_code` (it should be 460), and dispatch a compute shader that writes to a 3D `r8` image.

---

## 4. Feasibility: ModernGL feature checklist

| Engine need | GL feature | ModernGL API | Status |
|---|---|---|---|
| Distance cache, brick atlas | 3D textures, `R8_UNORM` | `ctx.texture3d(size, 1, dtype='f1')` | ✅ |
| Writing bricks from compute | `imageStore` on 3D image | `tex.bind_to_image(unit, read=False, write=True, format=...)` | ✅ |
| Brick map (pointer grid) | 3D `R32UI` texture or SSBO | `ctx.texture3d(..., dtype='u4')` or `ctx.buffer()` + `bind_to_storage_buffer` | ✅ |
| Edit list, BVH nodes | SSBOs (std430) | `buffer.bind_to_storage_buffer(binding)` | ✅ |
| Brick allocation (free list) | `atomicAdd` / `atomicExchange` on SSBO | GLSL only | ✅ |
| Variable-size work queues | `glDispatchComputeIndirect` | `ComputeShader.run_indirect(buffer, offset)` | ✅ |
| Ordering compute → render | `glMemoryBarrier` | `ctx.memory_barrier(barriers=...)` | ✅ |
| Hardware trilinear sampling | `sampler3D`, `LINEAR` filter | `tex.filter = (moderngl.LINEAR, moderngl.LINEAR)` | ✅ |
| Fullscreen ray march | fragment or compute shader | either | ✅ |
| GPU timing | `GL_TIME_ELAPSED` queries | `ctx.query(time=True)` | ✅ |
| Readback (collision mesh, raycasts) | buffer read | `buffer.read()` / `read_into` | ✅ (sync cost, so keep it small) |
| Subgroup ops (optional optimisation) | `GL_KHR_shader_subgroup` | GLSL extension | ✅ on radeonsi |
| Debug lines (BVH, AABBs) | line VAOs | `ctx.vertex_array(...).render(moderngl.LINES)` | ✅ |

**Verdict:** ModernGL covers the whole rendering and update architecture. There are no blockers, only performance budgeting. Python's per-call overhead (~µs per dispatch) is negligible if you do **tens of dispatches per frame, not thousands**. Batch work into a few large indirect dispatches.

### What does not port well, and the substitute

| Original | Problem in Python | Substitute |
|---|---|---|
| Jolt Physics (C++) | no mature, maintained Python binding | **PyBullet** (static triangle-mesh chunks plus dynamic convex bodies) or a **custom SDF collider** (§6.8) |
| Multithreaded CPU marching cubes | GIL; pure-Python loops are slow | **GPU marching cubes** in a compute shader, then read back vertices; or `numba.njit(parallel=True)`; or `skimage.measure.marching_cubes` |
| CPU/GPU-shared BVH | Python tree building is slow for thousands of edits | build in **numpy/numba** (SAH or median split, flattened to an array), or a GPU **LBVH** (Morton codes + radix sort) |

If CPU-side work ever becomes the bottleneck, the escape hatch is to move just that module to Rust (PyO3) or C++ (nanobind). The GL architecture doesn't need to change.

---

## 5. Data structures and memory budget

### 5.1 Units and clipmap configuration (starting values)
- Finest cell size `h0 = 0.05 m` (5 cm). Brick = 8 samples per axis = **7 cells** (see 5.2) ≈ 0.35 m.
- Brick-map resolution per level `B = 128³` entries; level 0 covers 128 × 0.35 ≈ **45 m**.
- **L = 8 levels** (0–7). Level 7 covers 45 × 2⁷ ≈ **5.7 km** (±2.9 km draw distance, matching his ~2.5 km).
- Total brick-map entries = 8 × 128³ ≈ **16.8 M**, close to his "20 million cells".

### 5.2 Brick layout (important detail)
Hardware trilinear filtering only works *inside* a contiguous block of texels. There are two common choices:
- **(A, recommended)** Store **8³ samples per brick covering 7³ cells**, so neighbouring bricks share their border samples. Every sample lookup inside a brick is a single hardware-filtered fetch with no seams. It wastes about 33% of samples but is the simplest option.
- (B) Store 8³ *cells* as 9³ or 10³ samples (with an apron for gradient normals). Closer to "8×8×8 bricks", but the atlas addressing is non-power-of-two.

Start with (A). Use 10³ samples (a 1-sample apron) later if central-difference normals show seams.

### 5.3 GPU resources

| Resource | Format | Size | Memory |
|---|---|---|---|
| Brick atlas (distance) | 3D `R8_UNORM`, 64×64×64 bricks of 8³ = 512³ texels | 262,144 brick slots | **128 MiB** |
| Brick atlas (material) | 3D `R8_UINT`, same layout (material id per sample) | | 128 MiB (*optional, phase 7*) |
| Brick map, 8 levels | 3D `R32UI` 128³ × 8 (or one 128×128×1024 texture) | 16.8 M entries | **64 MiB** |
| Brick free list | SSBO `uint[262144]` + counter | | 1 MiB |
| Edit list | SSBO, ~96 B/edit × 64 K | | 6 MiB |
| BVH nodes | SSBO, 32 B/node × 128 K | | 4 MiB |
| Dirty-brick work queue | SSBO + indirect args | | ~2–8 MiB |
| G-buffer / render target | RGBA16F + depth at internal resolution | | ~10 MiB |
| **Total** | | | **~220–350 MiB** of the ~1.5 GiB budget |

Brick-map entry encoding (32-bit):
```
0xFFFFFFFF = EMPTY_OUTSIDE   (whole brick d > +band)
0xFFFFFFFE = EMPTY_INSIDE    (whole brick d < -band)
0xFFFFFFFD = DIRTY/PENDING
else       = brick slot index (atlas coords = (idx % 64, idx/64 % 64, idx/4096) * 8)
```

### 5.4 Distance quantisation
Store `q = clamp(d / (band) * 0.5 + 0.5, 0, 1)` in 8 bits, where `band = k · h_level`.
- He uses about half a cell diagonal (`0.87 h`). **Start with `k = 2–4`.** A wider band lets the ray marcher take larger safe steps inside a brick and makes normals more robust. Shrink it later once everything works.
- Because `h` doubles per clipmap level, the same byte encodes 2× the distance at each coarser level. Pass `h_level` to the shader.

### 5.5 Edit record (std430)
```glsl
struct Edit {
    mat3x4 invTransform;   // world -> local (rotation, scale, translation)
    vec4   params;         // shape-specific (radius, half-extents, ...)
    vec4   aabbMin;        // .w = smooth k
    vec4   aabbMax;        // .w = scale factor (to correct distance)
    uint   shape;          // SPHERE, BOX, CAPSULE, ROUNDBOX, TORUS, CYL, TERRAIN...
    uint   op;             // UNION, SUBTRACT, INTERSECT, PAINT
    uint   material;
    uint   flags;          // SMOOTH, DYNAMIC, STAMPS_MATERIAL...
};
```
Edits are **order-dependent**: evaluation is a fold over the list in order. The BVH returns the edit indices overlapping a region, which you **sort by original index** (or keep sorted) before folding.

---

## 6. Phased implementation plan

Each phase ends with a **visible, testable result**. Don't start phase *n+1* until phase *n* has its debug views.

### Phase 0: Environment and skeleton (½ day)
- [ ] `flake.nix` dev shell (§3.2); verify `ctx.version_code == 460` and the renderer is radeonsi, **not llvmpipe**.
- [ ] `moderngl-window` app: fly camera (WASD + mouse), fixed-timestep loop, imgui panel, GPU timer queries per pass.
- [ ] Shader hot-reload (watch `shaders/*.glsl`, recompile on change, keep the old program on error).
- [ ] A small `#include` preprocessor for GLSL, since you'll share `sdf_lib.glsl` across passes.

Project layout:
```
sdf-engine/
  flake.nix
  engine/
    app.py            # window, loop, input
    gpu.py            # context helpers, shader loader/includes, timers
    edits.py          # Edit dataclass, packing to numpy struct array
    bvh.py            # AABB tree (numpy/numba), flatten + upload
    clipmap.py        # level origins, scrolling, dirty-region bookkeeping
    bricks.py         # atlas + brick map + free list resources
    render.py         # ray-march pass, debug passes
    physics.py        # collision mesh + pybullet bridge
    terrain.py        # terrain edit params
    debug.py          # imgui panels, line renderer
  shaders/
    sdf_lib.glsl      # primitives, smin/smax, ops (from iq)
    eval_scene.glsl   # fold over edits (with BVH/culled list)
    brick_classify.comp
    brick_fill.comp
    brick_free.comp
    raymarch.comp (or .frag)
    mc_collision.comp
    debug_*.glsl
  tests/
```

### Phase 1: Brute-force reference ray marcher (1–2 days)
Purpose: ground truth. Every later optimisation gets compared against this.
- [ ] `sdf_lib.glsl`: sphere, box, round box, capsule, cylinder, torus; `smin`/`smax` (iq polynomial or quadratic); union, subtract, intersect, smooth variants.
- [ ] Upload the edit list as an SSBO. A fullscreen pass sphere-traces it by folding over **all** edits per step.
- [ ] Normals by central differences or the tetrahedral technique; simple lighting plus AO from a few SDF samples.
- [ ] Mouse picking: CPU-side ray vs edit AABBs, then gizmo-drag an edit around. This is what the "dragging a cube" demos use.
- ✅ **Done when:** you can add, subtract and smooth-blend about 20 shapes interactively. Note the fps as the edit count grows, which shows the performance wall from chapter 1:56.

### Phase 2: 2D teaching prototype (optional, 1 day)
Rebuild his 2D visualisation: circle-smin-square, orange/blue distance shading, cursor distance circle, grid sampling, bilinear reconstruction (the yellow curve), then sparse cells and a 2D brick atlas. It's cheap, the same code shape as 3D, and builds intuition for the interpolation and corner-wobble artefacts.

### Phase 3: Dense cached grid, single level (2 days)
- [ ] One 3D `R8` texture of 256³ over a fixed box. A compute shader evaluates the scene at every texel (full brute-force fold).
- [ ] The ray marcher samples the texture (trilinear) instead of evaluating edits.
- [ ] Re-evaluate everything every frame, as in his first animation.
- ✅ **Done when:** visual output matches phase 1 apart from corner rounding; a "show reconstruction error" debug toggle works; the corner wobble is visible at coarse resolution.

### Phase 4: Sparse bricks (brick map + atlas), single level (3–5 days)
Core GPU pipeline, run when regions are dirty:
1. **Classify** (`brick_classify.comp`, one thread per brick-map cell in the dirty region): evaluate the SDF at the brick centre.
   - If `|d| > brickHalfDiagonal + band`, the brick is empty: write `EMPTY_OUTSIDE`/`EMPTY_INSIDE` and, if it previously held a slot, push that slot onto the free list.
   - Otherwise append the cell to the **fill queue** (atomic counter), allocating a slot by popping the free list if needed.
   - Write the indirect-dispatch args.
2. `ctx.memory_barrier()`.
3. **Fill** (`brick_fill.comp`, `local_size = 8×8×8`, one workgroup per queued brick, via `run_indirect`): each thread evaluates one sample, quantises it and `imageStore`s it into the atlas.
   - Optionally do a second compaction pass: if all 512 samples share a sign and exceed the band, free the brick again. The centre test is conservative.
4. Ray marcher:
   - Run a 3D DDA through the brick map.
   - `EMPTY_OUTSIDE` cells are skipped in one jump. Hitting `EMPTY_INSIDE` means you've hit inside: treat it as a surface hit at the entry point (this can happen at grazing angles).
   - For brick cells, compute the atlas coordinate and sphere-trace using `texture(atlas, uvw)`. Steps are bounded by the band; clamp to the brick exit point.
- Debug views: random colour per brick slot, allocation count / free-list size in imgui, an atlas slice viewer (flip through Z slices like he does).
- ✅ **Done when:** memory use is proportional to surface area; dragging a sphere shows bricks being allocated and freed live.

### Phase 5: BVH and incremental updates (4–6 days)
- [ ] `bvh.py`: AABB tree over edits. Edit AABB = shape bounds × transform, **inflated by the smooth radius `k`** and by the distance band.
  - For a few thousand edits, rebuilding every frame is fine with numba (binned SAH or median split).
  - Later, refit dynamic edits instead of rebuilding.
  - Flatten to an SSBO (`min, max, leftOrFirst, count`).
- [ ] GPU-side: `eval_scene.glsl` walks the BVH with a small stack and collects overlapping edit indices for the **brick's AABB once per workgroup** into shared memory, then sorts them by index. All 512 threads then fold over that short list. This culling is the big win over phase 3.
- [ ] Dirty tracking (CPU side): for every changed edit, `dirty += union(oldAABB, newAABB)`. For each clipmap level, convert to a brick-map index range and append to a dirty-region list. Classify and fill only those regions.
- [ ] Per-frame **budget**: cap the number of filled bricks per frame and carry the remainder over. Process the bricks nearest the camera first.
- [ ] Debug view: tint bricks regenerated this frame (his "regenerated bricks" view); draw BVH boxes as lines, coloured by depth.
- [ ] CPU raycast through the BVH plus exact sphere tracing of candidate edits, for gameplay picking (his raycast-sweep view).
- **Known incorrectness** (same as his): subtraction and smooth-union can change distances slightly beyond the inflated AABB. Mitigate by inflating with `band + k`. Accept small artefacts.
- ✅ **Done when:** a scene with 1000+ static edits plus a few moving ones updates at interactive rates, and the regen view shows that only local bricks change.

### Phase 6: Geometry clipmaps (5–8 days, the hardest phase)
- [ ] L levels, each a 128³ brick map with **toroidal (wrap-around) addressing**: `slot = worldBrick mod 128`. When the player moves one brick at level *l*, only a 1-brick-thick slab of that level becomes dirty, not the whole level.
- [ ] Level origins snap to that level's brick size (and to even multiples of the finer level for clean nesting).
- [ ] Ray marcher:
  - Start at the finest level that contains the ray origin.
  - When the ray leaves level *l*'s extent, continue in level *l+1*.
  - Within the inner region of level *l+1*, *always prefer the finest available level*. Equivalently, march coarse-to-fine by distance: `level = max(0, ceil(log2(dist / L0extent)))`.
- [ ] Level transitions: expect visible seams where surfaces cross from one resolution to the next. Options are (a) ignoring them at first, (b) blending distances from both levels in a transition band, or (c) dithered or temporal transitions.
- [ ] Atlas budgeting: about 260 K slots shared across all levels. Coarse levels need about the same brick count each, since constant on-screen size means roughly constant brick count per level. Track per-level usage in imgui.
- [ ] Debug view: colour by clipmap level, as he shows.
- ✅ **Done when:** you can fly 2 km across terrain at constant memory, and bricks visibly double in size at level boundaries.

### Phase 7: Terrain and materials (3–5 days)
- [ ] Terrain edit type: base SDF (a plane or large sphere) plus **iq-style fBM detail**. Each octave is a smooth union/intersection of a grid of randomly sized spheres, clipped to a shell around the current surface (https://iquilezles.org/articles/fbmsdf/). That gives true 3D overhangs.
- [ ] Special-case terrain as "edit 0", evaluated in closed form, so it doesn't fill the BVH. Expose octave count, amplitude and lacunarity in imgui; animating the octave count reproduces his "octaves being added" shot.
- [ ] Material atlas (`R8_UINT`) written during fill. Edits flagged `STAMPS_MATERIAL` write their material inside their volume (e.g. ore veins) even if they don't change the distance. Paint edits only change material near the surface.
- [ ] Shading by material id: triplanar textures or procedural colour, and a "gross" wet/subsurface look.
- ✅ **Done when:** tunnels dug into terrain show buried ore, and cubes blend smoothly into hillsides.

### Phase 8: Physics (5–10 days)
Pick one of the two approaches; option A can come first.

**Option A: custom SDF collisions (simplest, best for the player)**
- Player = capsule. Keep a CPU-side copy of the distance near the player:
  - read back a small (e.g. 4×4×4 brick) region of level 0 each frame, or
  - run a tiny compute pass that evaluates the distance and gradient at query points and reads back a few floats.
- Collision response: push out along the gradient by `radius − d`, apply slide and step-up logic. Spheres and boxes thrown by the player collide the same way, using point samples on the shape.
- Pros: no meshing, collisions match the rendered world exactly, and updates are instant.

**Option B: marching-cubes collision mesh + PyBullet (matches the video)**
- Collision chunks of e.g. 8×8×8 m around the player, at low resolution (e.g. 0.25 m cells).
- **GPU marching cubes** (`mc_collision.comp`): sample the SDF, emit triangles into an SSBO using an atomic counter, read back `count` plus vertices. This avoids the Python GIL issue that rules out his multithreaded CPU approach. The fallback is `skimage.measure.marching_cubes` on a read-back dense chunk.
- Feed chunks to PyBullet as static `GEOM_MESH` concave shapes. When an edit dirties a chunk, rebuild that chunk only (rate-limit to N chunks per frame).
- Dynamic bodies: any edit can become a PyBullet body with a convex hull or primitive shape. Every frame, copy the body's transform back into the edit, which marks its old and new AABBs dirty. That is the whole "any edit can be a physics body" trick.
- ✅ **Done when:** the tunnel gun works (a capsule-subtract edit locked to the camera) and the player can walk through the tunnel; the moving-hole demo makes objects fall in.

### Phase 9: Gameplay demos from the video (ongoing)
- [ ] **Tunnel gun**: a subtract-capsule edit parented to the camera. It is non-destructive: remove the edit and the tunnel closes.
- [ ] **Moving hole** (Donut County style): subtract-cylinder edit following the mouse; physics objects fall in.
- [ ] **Deep digging**: append subtract-sphere edits per dig action. Because edits are culled by BVH and cached in bricks, an unbounded edit count is fine. Consider **merging or baking** old static edits per region later.
- [ ] **Wall building**: additive box edits snapped to a grid.
- [ ] **Surface painting**: paint edits.
- [ ] **Sculpt mode**: smooth add/subtract brush (his "Sir Potato Face").
- [ ] "All debug views at once" toggle.

### Phase 10: Performance and polish
- Render the ray march at lower internal resolution plus upscaling (bilinear first, FSR1-style later), with optional temporal accumulation.
- Beam/cone pre-pass: march 8×8-pixel tiles at low resolution first to find a conservative start depth per tile. Large win on an iGPU.
- Store per-brick min |d| or a coarse occupancy bitmask for faster empty-space skipping.
- Shadows: sun shadows by marching the same structure (soft-shadow technique from iq), probably at half resolution.
- Async streaming: spread clipmap slab regeneration over frames, nearest first.
- Save and load scenes as a serialised edit list. The world is just the edit list.

---

## 7. Key shader sketches

**Scene fold (in the brick fill pass):**
```glsl
float evalScene(vec3 p, uint editIdx[MAX_LOCAL], uint n, out uint mat) {
    float d = terrainSDF(p);          // edit 0, closed-form
    mat = MAT_DIRT;
    for (uint i = 0; i < n; ++i) {
        Edit e = edits[editIdx[i]];
        vec3 lp = (e.invTransform * vec4(p, 1)).xyz;     // note: mat3x4 layout
        float s = shapeSDF(e.shape, lp, e.params) * e.aabbMax.w; // undo scale
        d = applyOp(e.op, d, s, e.aabbMin.w, mat, e.material);
    }
    return d;
}
```

**Brick fill (one workgroup = one brick):**
```glsl
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;
layout(r8, binding = 0) uniform writeonly image3D atlas;
shared uint sEdits[MAX_LOCAL]; shared uint sCount;
void main() {
    uint job = gl_WorkGroupID.x;                   // from fill queue
    BrickJob b = jobs[job];
    if (gl_LocalInvocationIndex == 0) gatherEditsBVH(b.aabb, sEdits, sCount);
    barrier();
    vec3 p = b.origin + vec3(gl_LocalInvocationID) * b.cellSize; // 8 samples = 7 cells
    uint m; float d = evalScene(p, sEdits, sCount, m);
    float q = clamp(d / (b.band) * 0.5 + 0.5, 0.0, 1.0);
    ivec3 t = ivec3(slotToAtlas(b.slot) * 8u + gl_LocalInvocationID);
    imageStore(atlas, t, vec4(q));
}
```
Gathering the edit list on a single thread is a bottleneck. Later, parallelise the BVH walk with a workgroup-cooperative traversal or a per-brick prepass.

**Inside-brick trilinear fetch:**
```glsl
// local in [0,7] cells -> texel centres [0.5, 7.5] of the 8 samples
vec3 uvw = (vec3(atlasBase) + 0.5 + local) / ATLAS_TEXELS;
float d = (texture(atlasTex, uvw).r - 0.5) * 2.0 * band;
```

---

## 8. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| iGPU too slow at native resolution | High | Lower internal resolution, beam pre-pass, regen budget per frame |
| Clipmap level seams and popping | High | Transition-band blending; accept at first; colour-coded debug views |
| AABB-based invalidation misses smooth-blend influence | Medium | Inflate AABBs by `k + band`; full-region rebuild hotkey for debugging |
| Atlas exhaustion (too many surface bricks) | Medium | Per-level budgets, LRU of far bricks, show slot usage; widen `h0` |
| Python overhead creeping in (per-edit GL calls, per-brick dispatches) | Medium | Only batched SSBO uploads (`buffer.write` from numpy) and indirect dispatch; profile with py-spy |
| GPU→CPU readback stalls (physics) | Medium | Double-buffer readbacks a frame late; use small query passes |
| Mesa/radeonsi driver quirks with large 3D images | Low | Keep `glslangValidator` lint; test 512³ R8 image early in Phase 0 |
| No swap and 13 GiB RAM → OOM | Low | Avoid huge numpy dense grids; enable zram |
| Scope: he's spent "quite some time" (likely years) on this | Certain | Phases 1–5 already make an impressive project. Treat 6–8 as stretch goals. |

---

## 9. Rough timeline (solo, part-time)

| Milestone | Phases | Est. |
|---|---|---|
| M1: Interactive brute-force SDF editor | 0, 1 (2) | 1 week |
| M2: Cached sparse bricks | 3, 4 | 2 weeks |
| M3: Incremental updates and BVH | 5 | 2 weeks |
| M4: Open world (clipmaps + terrain) | 6, 7 | 3–4 weeks |
| M5: Physics and gameplay toys | 8, 9 | 3+ weeks |
| M6: Performance pass on the 780M | 10 | ongoing |

---

## 10. Immediate next steps
1. Create `flake.nix` from §3.2 → `nix develop` → run the GL smoke test (renderer = radeonsi, GL 4.6, 512³ `r8` image write from compute).
2. Build Phase 0 (window, camera, imgui, timers, shader hot-reload).
3. Build the Phase 1 reference ray marcher, with the edit list as an SSBO.
