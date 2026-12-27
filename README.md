# sdf-engine

Python + ModernGL replication of a dynamic signed-distance-field game engine
(see [PLAN.md](PLAN.md) for the full plan, references and progress log).

This project was inspired by Mike Turitzin’s YouTube video [“I’m making a game engine based on dynamic signed distance fields (SDFs)”](https://www.youtube.com/watch?v=il-TXbn5iMA).

![A gold sphere moves through a rounded block with a cylindrical cutout as the camera sweeps around the scene](assets/sdf-demo.gif)

[Download the full-resolution still](assets/sdf-render.png)

## Run

```sh
nix develop                     # first run downloads deps + creates .venv with imgui-bundle
python scripts/smoke_test.py    # GPU feature check (expects radeonsi, GL 4.6, PASS)
python -m pytest -q tests       # GPU/CPU SDF parity tests
python run.py                   # interactive editor
```

## Controls

| Input | Action |
|---|---|
| RMB drag | look around |
| WASD / Q E | move / down, up (Shift = fast) |
| LMB on shape | select and drag (LMB on sky deselects) |
| wheel / Shift+wheel | scale / smooth radius of selected |
| 1–5 | spawn sphere / box / capsule / torus / cylinder at the crosshair |
| Tab / R / M / X | cycle op, rotate 15°, cycle material, delete (selected) |
| F1 | debug view: lit, step heatmap, normals, brick colours, regenerated bricks |
| F4 | renderer: sparse bricks / brute-force reference |
| G, F2/F3 | shadows, internal resolution down/up |

## Automation env vars

`SDF_SCREENSHOT=out.png` (save after `SDF_FRAMES` frames, then exit), `SDF_VIEW=0..4`,
`SDF_RENDERER=bricks|reference`, `SDF_CAM="x,y,z,yaw,pitch"`, `SDF_STRESS=N` (add N random
spheres), `SDF_ANIMATE=1` (orbit edit #1 every frame, which exercises incremental rebuilds).

## Layout

```
engine/   app.py (window, input, UI)   bricks.py (sparse cache)   edits.py (edit records)
          sdf_ref.py (numpy SDF)       camera.py                  gpu.py (shaders, timers)
shaders/  sdf_lib.glsl  bricks_common.glsl  brick_{classify,alloc_args,alloc,fill}.comp
          raymarch_ref.frag  raymarch_bricks.frag  common_shading.glsl  blit.frag
```
