"""GPU (shaders/sdf_lib.glsl) and CPU (engine/sdf_ref.py) must agree on the scene SDF."""
import numpy as np
import pytest

from engine import sdf_ref
from engine.edits import Edit, Op, Shape, pack_edits, quat_from_axis_angle
from engine.gpu import SHADER_DIR, preprocess

moderngl = pytest.importorskip("moderngl")


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_context(standalone=True, backend="egl", require=460)
    except Exception as exc:  # no GPU available
        pytest.skip(f"no GL 4.6 context: {exc}")
    yield c
    c.release()


EVAL_CS = """
#version 460
#include "sdf_lib.glsl"
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Edits { Edit edits[]; };
layout(std430, binding = 1) readonly buffer Pts { vec4 pts[]; };
layout(std430, binding = 2) writeonly buffer Out { float outD[]; };
uniform int uEditCount;
uniform int uCount;
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= uCount) return;
    vec3 p = pts[i].xyz;
    Sample S = Sample(groundSDF(p, 0.0), 0u, 0u, 0.0);
    for (int j = 0; j < uEditCount; ++j)
        applyEdit(S, edits[j].info.y, editDistance(edits[j], p), edits[j].misc.x, edits[j].info.z);
    outD[i] = S.d;
}
"""


def random_scene(rng, n=40):
    edits = []
    for _ in range(n):
        shape = Shape(int(rng.integers(0, len(Shape))))
        axis = rng.normal(size=3)
        edits.append(Edit(shape, Op(int(rng.integers(0, 3))), rng.uniform(-3, 3, 3),
                          rotation=quat_from_axis_angle(axis, rng.uniform(0, 6.28)),
                          scale=float(rng.uniform(0.5, 2.0)),
                          smooth=float(rng.choice([0.0, rng.uniform(0.01, 0.6)]))))
    return edits


def test_gpu_cpu_parity(ctx, tmp_path):
    rng = np.random.default_rng(1234)
    packed = pack_edits(random_scene(rng))
    pts = rng.uniform(-4, 4, (4096, 3))

    src_file = tmp_path / "eval.comp"
    src_file.write_text(EVAL_CS)
    # preprocess resolves includes relative to shaders/
    cs = ctx.compute_shader(preprocess(src_file))
    eb = ctx.buffer(packed.tobytes())
    pb = ctx.buffer(np.hstack([pts, np.zeros((len(pts), 1))]).astype(np.float32).tobytes())
    ob = ctx.buffer(reserve=len(pts) * 4)
    eb.bind_to_storage_buffer(0); pb.bind_to_storage_buffer(1); ob.bind_to_storage_buffer(2)
    cs["uEditCount"].value = len(packed)
    cs["uCount"].value = len(pts)
    cs.run((len(pts) + 63) // 64)
    gpu = np.frombuffer(ob.read(), dtype=np.float32)
    cpu = sdf_ref.scene_distance(packed, pts, ground=0.0)
    np.testing.assert_allclose(gpu, cpu, atol=2e-4, rtol=1e-4)


def test_pick_and_raymarch():
    packed = pack_edits([Edit(Shape.SPHERE, Op.UNION, (0, 1, 0), params=(0.5,))])
    t = sdf_ref.raymarch(packed, (0, 1, 5), (0, 0, -1), ground=None)
    assert t == pytest.approx(4.5, abs=1e-2)
    assert sdf_ref.pick_edit(packed, (0, 1, 0.5)) == 0


def test_aabb_contains_surface():
    rng = np.random.default_rng(7)
    for e in random_scene(rng, 20):
        lo, hi = e.aabb()
        packed = pack_edits([e])
        # sample points just outside the AABB must be outside the shape
        p = rng.uniform(lo - 1, hi + 1, (2000, 3))
        outside = np.any((p < lo) | (p > hi), axis=1)
        d = sdf_ref.edit_distance(packed[0], p)
        assert np.all(d[outside] > -1e-6)
