"""Phase 0 GPU smoke test (headless, EGL).

Checks: real GPU (not llvmpipe), GL 4.6, compute shader writing a 512^3 r8 3D image
(the brick-atlas size from PLAN.md §5.3), SSBO atomics and indirect dispatch.
Run:  python scripts/smoke_test.py
"""
import sys
import time

import moderngl
import numpy as np


def main() -> int:
    ctx = moderngl.create_context(standalone=True, backend="egl", require=460)
    info = ctx.info
    renderer = info["GL_RENDERER"]
    print(f"GL_RENDERER : {renderer}")
    print(f"GL_VERSION  : {info['GL_VERSION']}")
    print(f"version_code: {ctx.version_code}")
    print(f"max 3D tex  : {info['GL_MAX_3D_TEXTURE_SIZE']}")
    print(f"max compute work group invocations: {info['GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS']}")
    ok = True
    if "llvmpipe" in renderer.lower():
        print("FAIL: running on llvmpipe (software) - GPU driver not found")
        ok = False

    # --- 512^3 R8 atlas write from compute (8^3 workgroups, like brick fill)
    N = 512
    atlas = ctx.texture3d((N, N, N), 1, dtype="f1")
    cs = ctx.compute_shader("""
        #version 460
        layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;
        layout(r8, binding = 0) uniform writeonly image3D atlas;
        layout(std430, binding = 1) buffer Counter { uint count; uint indirect[3]; };
        void main() {
            ivec3 p = ivec3(gl_GlobalInvocationID);
            float d = length(vec3(p) - 256.0) - 200.0;           // sphere SDF
            imageStore(atlas, p, vec4(clamp(d / 8.0 * 0.5 + 0.5, 0.0, 1.0)));
            if (abs(d) < 1.0) atomicAdd(count, 1u);
            if (gl_GlobalInvocationID == uvec3(0)) { indirect[0] = 2u; indirect[1] = 1u; indirect[2] = 1u; }
        }
    """)
    counter = ctx.buffer(np.zeros(4, dtype=np.uint32).tobytes())
    atlas.bind_to_image(0, read=False, write=True)
    counter.bind_to_storage_buffer(1)
    t0 = time.perf_counter()
    q = ctx.query(time=True)
    with q:
        cs.run(N // 8, N // 8, N // 8)
    ctx.memory_barrier()
    ctx.finish()
    cpu_ms = (time.perf_counter() - t0) * 1e3
    gpu_ms = q.elapsed / 1e6
    count, *ind = np.frombuffer(counter.read(), dtype=np.uint32)
    print(f"512^3 fill  : GPU {gpu_ms:.2f} ms (wall {cpu_ms:.1f} ms), {N**3/1e6:.0f}M texels, "
          f"{count} near-surface texels")

    # spot-check values through a readback of one Z slice
    data = np.frombuffer(atlas.read(), dtype=np.uint8).reshape(N, N, N)
    centre, corner = data[256, 256, 256], data[0, 0, 0]
    print(f"texel centre={centre} (expect 0) corner={corner} (expect 255)")
    if centre != 0 or corner != 255 or count == 0:
        print("FAIL: unexpected atlas contents")
        ok = False

    # --- indirect dispatch using the args written above
    out = ctx.buffer(reserve=4)
    out.write(np.zeros(1, np.uint32).tobytes())
    cs2 = ctx.compute_shader("""
        #version 460
        layout(local_size_x = 64) in;
        layout(std430, binding = 2) buffer Out { uint n; };
        void main() { atomicAdd(n, 1u); }
    """)
    out.bind_to_storage_buffer(2)
    cs2.run_indirect(counter, offset=4)
    ctx.finish()
    n = np.frombuffer(out.read(), np.uint32)[0]
    print(f"indirect    : {n} invocations (expect 128)")
    if n != 128:
        ok = False

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
