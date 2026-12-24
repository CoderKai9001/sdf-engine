#version 460
// Upscale the internal-resolution render target to the window.
uniform sampler2D uTex;
in vec2 vUV;
out vec4 fragColor;
void main() {
    fragColor = texture(uTex, vUV);
    // crosshair (spawn target)
    vec2 px = (vUV - 0.5) * vec2(textureSize(uTex, 0)) / vec2(textureSize(uTex, 0).y) * 600.0;
    if ((abs(px.x) < 0.8 && abs(px.y) < 6.0) || (abs(px.y) < 0.8 && abs(px.x) < 6.0))
        fragColor.rgb = 1.0 - fragColor.rgb;
}
