// Shared camera / shading helpers for the ray-march passes.

uniform mat4  uInvViewProj;
uniform vec3  uCamPos;
uniform vec3  uSunDir;      // normalized, pointing toward the sun
uniform int   uDebugMode;   // 0 lit, 1 step heatmap, 2 normals, 3 distance-to-hit

const vec3 PALETTE[8] = vec3[8](
    vec3(0.80, 0.78, 0.74),  // 0 stone
    vec3(0.85, 0.35, 0.25),  // 1 brick red
    vec3(0.25, 0.55, 0.85),  // 2 blue
    vec3(0.95, 0.75, 0.25),  // 3 gold
    vec3(0.35, 0.70, 0.35),  // 4 grass
    vec3(0.55, 0.40, 0.30),  // 5 dirt
    vec3(0.80, 0.45, 0.75),  // 6 pink
    vec3(0.15, 0.15, 0.18)   // 7 charcoal
);

vec3 rayDirFromUV(vec2 uv) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec4 w = uInvViewProj * ndc;
    return normalize(w.xyz / w.w - uCamPos);
}

vec3 skyColor(vec3 rd) {
    float t = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky = mix(vec3(0.75, 0.80, 0.85), vec3(0.30, 0.50, 0.85), pow(t, 0.7));
    float sun = pow(max(dot(rd, uSunDir), 0.0), 400.0);
    return sky + vec3(1.0, 0.9, 0.7) * sun * 4.0;
}

vec3 heatmap(float x) {   // 0..1 -> blue..red
    x = clamp(x, 0.0, 1.0);
    return clamp(vec3(1.5 * x, 1.5 - abs(2.0 * x - 1.0) * 1.5, 1.5 * (1.0 - x)) , 0.0, 1.0);
}

vec3 shade(vec3 albedo, vec3 n, vec3 rd, float shadow, float ao) {
    float dif = max(dot(n, uSunDir), 0.0) * shadow;
    float hem = 0.5 + 0.5 * n.y;
    vec3 col = albedo * (vec3(1.0, 0.95, 0.85) * dif * 1.6 + vec3(0.35, 0.45, 0.6) * hem * ao * 0.8);
    float spec = pow(max(dot(reflect(rd, n), uSunDir), 0.0), 32.0) * shadow;
    col += 0.15 * spec;
    return col;
}

vec3 tonemap(vec3 c) {
    c = c / (1.0 + c);              // Reinhard
    return pow(c, vec3(1.0 / 2.2));
}
