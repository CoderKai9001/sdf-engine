#version 460
// Phase 4: render from the sparse distance cache.
// 3D-DDA through the brick map skips empty bricks; inside an allocated brick we
// sphere-trace the trilinearly-interpolated cached distances (one texture fetch each).
#include "sdf_lib.glsl"
#include "bricks_common.glsl"
#include "common_shading.glsl"

layout(std430, binding = 0) readonly buffer Edits  { Edit edits[]; };
layout(std430, binding = 1) readonly buffer Bounds { EditBounds bounds[]; };

uniform sampler3D uAtlasTex;
uniform int   uEditCount;
uniform float uGround;
uniform int   uSelected;
uniform bool  uShadows;
uniform int   uMaxSteps;      // max brick-map cells visited

in vec2 vUV;
out vec4 fragColor;

// ------------------------------------------------------------------ cache sampling
vec3 atlasUVW(uint slot, vec3 local) {           // local in [0,7] sample units
    vec3 base = vec3(slotToAtlasBrick(slot) * BRICK_SAMPLES);
    return (base + 0.5 + clamp(local, 0.0, 7.0)) / ATLAS_TEXELS;
}

float sampleBrick(uint slot, vec3 local) {
    return decodeDistance(textureLod(uAtlasTex, atlasUVW(slot, local), 0.0).r);
}

// Cached distance at an arbitrary world point (+/- band outside allocated bricks).
float worldDistance(vec3 p) {
    float B = brickSize();
    vec3 g = (p - uMapOrigin) / B;
    ivec3 c = ivec3(floor(g));
    if (!inMap(c)) return uBand;
    uint v = brickMap[cellIndex(c)];
    if (v == EMPTY_OUTSIDE) return uBand;
    if (v == EMPTY_INSIDE) return -uBand;
    return sampleBrick(v, (g - vec3(c)) * float(BRICK_CELLS));
}

vec3 cachedNormal(vec3 p) {
    float e = 0.5 * uCellSize;
    const vec2 k = vec2(1, -1);
    return normalize(k.xyy * worldDistance(p + k.xyy * e) + k.yyx * worldDistance(p + k.yyx * e) +
                     k.yxy * worldDistance(p + k.yxy * e) + k.xxx * worldDistance(p + k.xxx * e));
}

vec2 boxIntersect(vec3 ro, vec3 invRd, vec3 bmin, vec3 bmax) {
    vec3 t0 = (bmin - ro) * invRd, t1 = (bmax - ro) * invRd;
    vec3 tmin = min(t0, t1), tmax = max(t0, t1);
    return vec2(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

struct Hit { bool hit; float t; uint slot; int cells; int steps; };

Hit traceBricks(vec3 ro, vec3 rd, float tLimit, int maxCells) {
    Hit H = Hit(false, 0.0, 0u, 0, 0);
    float B = brickSize();
    vec3 invRd = 1.0 / (abs(rd) + 1e-12) * sign(rd + 1e-12);   // avoid inf/NaN
    vec3 mapMax = uMapOrigin + vec3(uMapDims) * B;
    vec2 tb = boxIntersect(ro, invRd, uMapOrigin, mapMax);
    if (tb.x > tb.y || tb.y < 0.0) return H;
    float t = max(tb.x, 0.0);
    float tEnd = min(tb.y, tLimit);

    vec3 g = (ro + rd * (t + 1e-4) - uMapOrigin) / B;
    ivec3 c = clamp(ivec3(floor(g)), ivec3(0), uMapDims - 1);
    ivec3 stp = ivec3(sign(rd));
    vec3 tDelta = abs(B * invRd);
    vec3 nextBoundary = uMapOrigin + (vec3(c) + max(vec3(stp), 0.0)) * B;
    vec3 tMax = (nextBoundary - ro) * invRd;
    float eps = 0.02 * uCellSize;

    for (int i = 0; i < maxCells; ++i) {
        H.cells++;
        float tExit = min(min(tMax.x, tMax.y), tMax.z);
        uint v = brickMap[cellIndex(c)];
        if (v == EMPTY_INSIDE) { H.hit = true; H.t = t; H.slot = v; return H; }
        if (IS_SLOT(v)) {
            vec3 lo = uMapOrigin + vec3(c) * B;
            float tt = t;
            for (int s = 0; s < 48 && tt <= tExit + eps; ++s) {
                H.steps++;
                vec3 local = (ro + rd * tt - lo) / uCellSize;
                float d = sampleBrick(v, local);
                if (d < eps) { H.hit = true; H.t = tt; H.slot = v; return H; }
                tt += max(d, eps);
            }
        }
        t = tExit;
        if (t > tEnd) break;
        if (tMax.x < tMax.y && tMax.x < tMax.z) { c.x += stp.x; tMax.x += tDelta.x; }
        else if (tMax.y < tMax.z)                { c.y += stp.y; tMax.y += tDelta.y; }
        else                                     { c.z += stp.z; tMax.z += tDelta.z; }
        if (!inMap(c)) break;
    }
    return H;
}

// Material is still evaluated from the edit list at the hit point (one eval per pixel);
// PLAN.md phase 7 replaces this with a material atlas.
Sample materialAt(vec3 p) {
    Sample S = Sample(groundSDF(p, uGround), 4u, 4u, 0.0);
    for (int i = 0; i < uEditCount; ++i) {
        // pad by the band: the cached surface may sit slightly outside an edit's tight AABB
        if (any(lessThan(p, bounds[i].lo.xyz - uBand)) || any(greaterThan(p, bounds[i].hi.xyz + uBand))) continue;
        Edit e = edits[i];
        applyEdit(S, e.info.y, editDistance(e, p), e.misc.x, e.info.z);
    }
    return S;
}

float cachedAO(vec3 p, vec3 n) {
    float occ = 0.0, sca = 1.0;
    for (int i = 1; i <= 4; ++i) {
        float h = 0.6 * uBand * float(i) / 4.0;
        occ += (h - worldDistance(p + n * h)) * sca;
        sca *= 0.75;
    }
    return clamp(1.0 - 3.0 * occ / uBand, 0.0, 1.0);
}

uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }

void main() {
    vec3 ro = uCamPos;
    vec3 rd = rayDirFromUV(vUV);
    Hit H = traceBricks(ro, rd, 1e9, uMaxSteps);

    vec3 col;
    if (uDebugMode == 1) {
        col = heatmap(float(H.cells + H.steps) / 256.0);
    } else if (!H.hit) {
        col = skyColor(rd);
    } else {
        vec3 p = ro + rd * H.t;
        vec3 n = cachedNormal(p);
        vec3 albedo;
        if (uDebugMode == 4) {
            bool fresh = IS_SLOT(H.slot) && slotStamp[H.slot] == uFrame;
            albedo = fresh ? vec3(1.0, 0.25, 0.1) : vec3(0.55);
        } else if (uDebugMode == 3) {
            uint h = hash(H.slot);
            albedo = vec3(h & 255u, (h >> 8) & 255u, (h >> 16) & 255u) / 255.0 * 0.8 + 0.2;
        } else {
            Sample S = materialAt(p);
            albedo = mix(PALETTE[S.mA & 7u], PALETTE[S.mB & 7u], S.t);
            if (S.mA == 4u && S.mB == 4u && n.y > 0.9) {
                vec2 cc = floor(p.xz);
                albedo *= 0.85 + 0.15 * mod(cc.x + cc.y, 2.0);
            }
        }
        if (uSelected >= 0 && abs(editDistance(edits[uSelected], p)) < 0.01 + 0.002 * H.t)
            albedo = mix(albedo, vec3(1.0, 0.85, 0.2), 0.6);
        float sh = 1.0;
        if (uShadows) {
            Hit S2 = traceBricks(p + n * 2.0 * uCellSize, uSunDir, 60.0, 256);
            sh = S2.hit ? 0.0 : 1.0;
        }
        float ao = cachedAO(p, n);
        col = (uDebugMode == 2) ? n * 0.5 + 0.5 : shade(albedo, n, rd, sh, ao);
        col = mix(col, skyColor(rd), 1.0 - exp(-0.004 * H.t));
    }
    fragColor = vec4(uDebugMode == 1 || uDebugMode == 2 ? col : tonemap(col), 1.0);
}
