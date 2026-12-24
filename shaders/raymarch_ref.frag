#version 460
// Phase 1: brute-force reference ray marcher. Every step folds over ALL edits.
// This is the ground truth later (cached / sparse) renderers are compared against.
#include "sdf_lib.glsl"
#include "common_shading.glsl"

layout(std430, binding = 0) readonly buffer Edits { Edit edits[]; };

uniform int   uEditCount;
uniform float uGround;
uniform int   uSelected;     // -1 = none
uniform bool  uShadows;
uniform int   uMaxSteps;

in vec2 vUV;
out vec4 fragColor;

Sample mapScene(vec3 p) {
    Sample S = Sample(groundSDF(p, uGround), 4u, 4u, 0.0);
    for (int i = 0; i < uEditCount; ++i) {
        Edit e = edits[i];
        applyEdit(S, e.info.y, editDistance(e, p), e.misc.x, e.info.z);
    }
    return S;
}

float map(vec3 p) { return mapScene(p).d; }

vec3 calcNormal(vec3 p, float t) {
    float h = 0.0005 * max(1.0, t);
    const vec2 k = vec2(1, -1);
    return normalize(k.xyy * map(p + k.xyy * h) + k.yyx * map(p + k.yyx * h) +
                     k.yxy * map(p + k.yxy * h) + k.xxx * map(p + k.xxx * h));
}

float softShadow(vec3 ro, vec3 rd, float tmax) {
    float res = 1.0, t = 0.02;
    for (int i = 0; i < 48 && t < tmax; ++i) {
        float h = map(ro + rd * t);
        res = min(res, 8.0 * h / t);
        if (res < 0.01) break;
        t += clamp(h, 0.02, 1.0);
    }
    return clamp(res, 0.0, 1.0);
}

float calcAO(vec3 p, vec3 n) {
    float occ = 0.0, sca = 1.0;
    for (int i = 1; i <= 4; ++i) {
        float h = 0.04 * float(i);
        occ += (h - map(p + n * h)) * sca;
        sca *= 0.7;
    }
    return clamp(1.0 - 2.5 * occ, 0.0, 1.0);
}

void main() {
    vec3 ro = uCamPos;
    vec3 rd = rayDirFromUV(vUV);

    const float TMAX = 300.0;
    float t = 0.0;
    int steps = 0;
    bool hit = false;
    for (; steps < uMaxSteps; ++steps) {
        float d = map(ro + rd * t);
        if (abs(d) < 0.0005 * t + 1e-4) { hit = true; break; }
        t += d;
        if (t > TMAX) break;
    }

    vec3 col;
    if (uDebugMode == 1) {
        col = heatmap(float(steps) / float(uMaxSteps));
    } else if (!hit) {
        col = skyColor(rd);
    } else {
        vec3 p = ro + rd * t;
        vec3 n = calcNormal(p, t);
        Sample S = mapScene(p);
        vec3 albedo = mix(PALETTE[S.mA & 7u], PALETTE[S.mB & 7u], S.t);
        // ground checker so motion is readable
        if (S.mA == 4u && S.mB == 4u && n.y > 0.9) {
            vec2 c = floor(p.xz);
            albedo *= 0.85 + 0.15 * mod(c.x + c.y, 2.0);
        }
        if (uSelected >= 0 && abs(editDistance(edits[uSelected], p)) < 0.01 + 0.002 * t)
            albedo = mix(albedo, vec3(1.0, 0.85, 0.2), 0.6);
        float sh = uShadows ? softShadow(p + n * 0.01, uSunDir, 40.0) : 1.0;
        float ao = calcAO(p, n);
        col = (uDebugMode == 2) ? n * 0.5 + 0.5 : shade(albedo, n, rd, sh, ao);
        // distance fog
        col = mix(col, skyColor(rd), 1.0 - exp(-0.004 * t));
    }
    fragColor = vec4(uDebugMode == 2 || uDebugMode == 1 ? col : tonemap(col), 1.0);
}
