// sdf_lib.glsl - primitives, boolean ops and the edit record shared by all passes.
// Keep in sync with engine/edits.py (EDIT_DTYPE, shape/op enums) and engine/sdf_ref.py.

#define SHAPE_SPHERE   0u
#define SHAPE_BOX      1u
#define SHAPE_CAPSULE  2u
#define SHAPE_TORUS    3u
#define SHAPE_CYLINDER 4u

#define OP_UNION     0u
#define OP_SUBTRACT  1u
#define OP_INTERSECT 2u

// 96 bytes, std430-compatible (only vec4/uvec4 members).
struct Edit {
    vec4  inv0;     // rows of the world->local 3x4 affine transform (includes 1/scale)
    vec4  inv1;
    vec4  inv2;
    vec4  params;   // shape parameters (see sdShape)
    vec4  misc;     // x = smooth radius k (world units), y = uniform scale, zw = unused
    uvec4 info;     // x = shape, y = op, z = material, w = flags
};

// ---------------------------------------------------------------- primitives
float sdSphere(vec3 p, float r) { return length(p) - r; }

float sdRoundBox(vec3 p, vec3 b, float r) {
    vec3 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

// vertical capsule: half-height h (segment), radius r
float sdCapsule(vec3 p, float h, float r) {
    p.y -= clamp(p.y, -h, h);
    return length(p) - r;
}

// torus in XZ plane: major R, minor r
float sdTorus(vec3 p, float R, float r) {
    vec2 q = vec2(length(p.xz) - R, p.y);
    return length(q) - r;
}

// vertical cylinder: radius r, half-height h
float sdCylinder(vec3 p, float r, float h) {
    vec2 d = abs(vec2(length(p.xz), p.y)) - vec2(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

float sdShape(uint shape, vec3 p, vec4 prm) {
    switch (shape) {
        case SHAPE_SPHERE:   return sdSphere(p, prm.x);
        case SHAPE_BOX:      return sdRoundBox(p, prm.xyz, prm.w);
        case SHAPE_CAPSULE:  return sdCapsule(p, prm.x, prm.y);
        case SHAPE_TORUS:    return sdTorus(p, prm.x, prm.y);
        case SHAPE_CYLINDER: return sdCylinder(p, prm.x, prm.y);
    }
    return 1e9;
}

float editDistance(Edit e, vec3 p) {
    vec4 hp = vec4(p, 1.0);
    vec3 lp = vec3(dot(e.inv0, hp), dot(e.inv1, hp), dot(e.inv2, hp));
    return sdShape(e.info.x, lp, e.params) * e.misc.y;
}

// ---------------------------------------------------------------- operators
// Polynomial smooth ops (iq). `d`/`m` are the accumulated scene distance/material,
// `s`/`sm` the new edit. Material is carried as a float blend weight between two ids
// (mA, mB, t) so smooth unions produce smooth colour transitions.
struct Sample { float d; uint mA; uint mB; float t; };   // material = mix(mA, mB, t)

void applyEdit(inout Sample S, uint op, float s, float k, uint mat) {
    if (op == OP_UNION) {
        if (k < 1e-5) {
            if (s < S.d) { S.d = s; S.mA = mat; S.mB = mat; S.t = 0.0; }
            return;
        }
        float h = clamp(0.5 + 0.5 * (S.d - s) / k, 0.0, 1.0);   // h=1 -> new shape
        S.d = mix(S.d, s, h) - k * h * (1.0 - h);
        // collapse current blend to its dominant id, then blend toward the new one
        uint cur = (S.t < 0.5) ? S.mA : S.mB;
        S.mA = cur; S.mB = mat; S.t = h;
    } else if (op == OP_SUBTRACT) {
        if (k < 1e-5) { S.d = max(S.d, -s); return; }
        float h = clamp(0.5 - 0.5 * (S.d + s) / k, 0.0, 1.0);
        S.d = mix(S.d, -s, h) + k * h * (1.0 - h);
    } else { // OP_INTERSECT
        if (k < 1e-5) { S.d = max(S.d, s); return; }
        float h = clamp(0.5 - 0.5 * (S.d - s) / k, 0.0, 1.0);
        S.d = mix(S.d, s, h) + k * h * (1.0 - h);
    }
}

// Ground (stand-in for the terrain "edit 0", see PLAN.md phase 7).
float groundSDF(vec3 p, float height) { return p.y - height; }
