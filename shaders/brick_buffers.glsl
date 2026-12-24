// Buffers used by the brick build passes (classify -> alloc -> fill).
#include "sdf_lib.glsl"
#include "bricks_common.glsl"

layout(std430, binding = 0) readonly buffer Edits  { Edit edits[]; };
layout(std430, binding = 1) readonly buffer Bounds { EditBounds bounds[]; };
// free-slot stack: freeTop = number of free slots
layout(std430, binding = 3) buffer FreeList { int freeTop; int _fpad[3]; uint freeSlots[]; };
// fill jobs; the header doubles as glDispatchComputeIndirect args (x = job count)
layout(std430, binding = 4) buffer Jobs { uint jobCount; uint jobY; uint jobZ; uint _jpad; uvec2 jobs[]; };
// cells that need a newly allocated slot
layout(std430, binding = 5) buffer AllocList { uint allocCount; uint allocGroups; uint allocY; uint allocZ; uint allocCells[]; };
layout(std430, binding = 6) buffer Stats { uint overflow; uint filled; uint freed; uint allocated; };

uniform int   uEditCount;
uniform float uGround;

bool overlaps(EditBounds b, vec3 lo, vec3 hi) {
    return all(lessThanEqual(b.lo.xyz, hi)) && all(greaterThanEqual(b.hi.xyz, lo));
}

ivec3 cellFromIndex(uint idx) {
    int i = int(idx);
    return ivec3(i % uMapDims.x, (i / uMapDims.x) % uMapDims.y, i / (uMapDims.x * uMapDims.y));
}

void enqueueFill(uint cell, uint slot) {
    uint k = atomicAdd(jobCount, 1u);
    jobs[k] = uvec2(cell, slot);
}
