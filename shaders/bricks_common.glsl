// bricks_common.glsl - sparse distance cache: brick map + brick atlas (PLAN.md §5).
//
// A brick stores 8^3 distance samples covering 7^3 cells (neighbouring bricks share
// border samples, so hardware trilinear filtering never crosses a brick boundary).
// Brick-map cell c covers world box [uMapOrigin + c*B, uMapOrigin + (c+1)*B], B = 7h.

#define BRICK_SAMPLES 8
#define BRICK_CELLS   7
#define ATLAS_BRICKS  64            // atlas is 64^3 bricks = 512^3 texels
#define ATLAS_TEXELS  512.0

#define EMPTY_OUTSIDE 0xFFFFFFFFu
#define EMPTY_INSIDE  0xFFFFFFFEu
#define IS_SLOT(v)    ((v) < 0xFFFFFFF0u)

uniform vec3  uMapOrigin;   // world position of brick-map cell (0,0,0) corner
uniform ivec3 uMapDims;     // brick-map size in bricks
uniform float uCellSize;    // h: distance between samples (world units)
uniform float uBand;        // stored distance range is [-uBand, +uBand]

layout(std430, binding = 2) buffer BrickMap { uint brickMap[]; };
// frame number at which each atlas slot was last filled (debug: regenerated-bricks view)
layout(std430, binding = 7) buffer SlotStamp { uint slotStamp[]; };
uniform uint uFrame;

float brickSize() { return uCellSize * float(BRICK_CELLS); }

int cellIndex(ivec3 c) { return c.x + uMapDims.x * (c.y + uMapDims.y * c.z); }

bool inMap(ivec3 c) { return all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, uMapDims)); }

ivec3 slotToAtlasBrick(uint slot) {
    return ivec3(slot % ATLAS_BRICKS, (slot / ATLAS_BRICKS) % ATLAS_BRICKS, slot / (ATLAS_BRICKS * ATLAS_BRICKS));
}

float encodeDistance(float d) { return clamp(d / uBand * 0.5 + 0.5, 0.0, 1.0); }
float decodeDistance(float q) { return (q - 0.5) * 2.0 * uBand; }

// Edit bounds for culling (inflated by the smooth radius on the CPU).
struct EditBounds { vec4 lo; vec4 hi; };
