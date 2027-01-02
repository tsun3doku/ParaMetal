#version 450

layout(location = 0) in vec3 vWorldPosition;
layout(location = 1) flat in uint vCellId;

layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
layout(location = 2) out vec4 gPosition;
layout(location = 3) out vec4 gMaterial;

layout(push_constant) uniform PushConstants {
    float canonicalToWorldScale;
} pc;

layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    vec3 color;
} ubo;

layout(std430, binding = 1) readonly buffer SeedBuffer {
    vec4 seeds[]; // xyz, w=padding
};

layout(std430, binding = 2) readonly buffer NeighborOffsetsBuffer {
    uint cellNeighborOffsets[];
};

layout(std430, binding = 3) readonly buffer NeighborBuffer {
    uint cellNeighbors[];
};

layout(binding = 4) uniform sampler2D wireframe;

const float WIRE_DIST_WIDTH = 0.005;
const float EXIT_PLANE_DEPTH_SCALE = 0.90;
const float EXIT_PLANE_MIN_DEPTH = 0.08;
const float INTERIOR_EDGE_WIDTH = 0.035;
const float INTERIOR_EDGE_STRENGTH = 0.6;
const float VORONOI_ROUGHNESS = 0.05;
const float VORONOI_METALNESS = 0.0;
const float VORONOI_LIGHTING_MIX = 0.5;

vec4 voronoiMaterial() {
    return vec4(VORONOI_ROUGHNESS, VORONOI_METALNESS, VORONOI_LIGHTING_MIX, 0.0);
}

void writeVoronoiSurface(vec3 albedo, vec3 surfaceNormal) {
    gAlbedo = vec4(albedo, 1.0);
    gNormal = vec4(surfaceNormal, 0.0);
    gPosition = vec4(vWorldPosition, 0.0);
    gMaterial = voronoiMaterial();
}

vec3 applyWireMask(vec3 baseColor, float wireMask) {
    return mix(baseColor, vec3(0.0), wireMask);
}

vec3 paletteColor(uint cellID) {
    const float goldenRatio = 0.618033988749895;
    float randomVal = fract(float(cellID) * goldenRatio);
    int index = int(randomVal * 7.0);

    vec3 palette[7] = vec3[](
        vec3(0.510, 0.765, 0.941),
        vec3(0.812, 0.922, 1.000),
        vec3(0.976, 0.922, 0.651),
        vec3(1.000, 0.820, 0.871),
        vec3(1.000, 0.600, 0.750),
        vec3(0.647, 0.949, 0.776),
        vec3(0.780, 0.640, 0.940)
    );

    vec3 sRGB = palette[index];
    vec3 linearColor = pow(sRGB, vec3(2.2));

    float saturation = 1.2;
    float luminance = dot(linearColor, vec3(0.2126, 0.7152, 0.0722));
    linearColor = mix(vec3(luminance), linearColor, saturation);

    return linearColor;
}

vec3 safeNormalize(vec3 v, vec3 fallback) {
    float len2 = dot(v, v);
    if (len2 < 1e-12) {
        return fallback;
    }
    return v * inversesqrt(len2);
}

vec3 worldSpaceViewRay(vec3 worldPosition) {
    vec3 cameraPos = inverse(ubo.view)[3].xyz;
    return normalize(worldPosition - cameraPos);
}

bool seedBisectorPlane(vec3 cellPos, uint neighborID, out vec3 planeNormal, out vec3 midpoint) {
    if (neighborID >= seeds.length()) return false;
    vec3 d = cellPos - seeds[neighborID].xyz;
    planeNormal = safeNormalize(d, vec3(0.0));
    midpoint = (cellPos + seeds[neighborID].xyz) * 0.5;
    return dot(planeNormal, planeNormal) > 0.0;
}

vec3 applyExitPlaneShading(vec3 baseColor, float exitDepth, vec3 exitPlaneNormal, float seedDistanceHint, vec3 viewRayWorld) {
    float depth01 = clamp(exitDepth / max(seedDistanceHint * EXIT_PLANE_DEPTH_SCALE, 1e-6), 0.0, 1.0);
    if (exitDepth >= 1e30 || depth01 < EXIT_PLANE_MIN_DEPTH) {
        return baseColor;
    }

    vec3 wallNormal = safeNormalize(exitPlaneNormal, vec3(0.0, 0.0, 1.0));
    float viewFacing = abs(dot(wallNormal, safeNormalize(-viewRayWorld, vec3(0.0, 0.0, 1.0))));
    float wallLight = mix(0.62, 0.94, viewFacing);
    float luminance = dot(baseColor, vec3(0.2126, 0.7152, 0.0722));
    return mix(vec3(luminance), baseColor, 1.10) * wallLight;
}

float interiorWallEdgeMask(uint cellID, uint exitNeighborID, vec3 cellPos, vec3 exitPlaneNormal, vec3 hitPos, vec3 dHitPosDx, vec3 dHitPosDy) {
    if (exitNeighborID == 0xFFFFFFFF) return 0.0;
    if (cellID >= seeds.length() ||
        cellID >= cellNeighborOffsets.length() ||
        cellID + 1u >= cellNeighborOffsets.length()) return 0.0;

    float edgeMask = 0.0;
    vec3 exitNormal = safeNormalize(exitPlaneNormal, vec3(0.0, 0.0, 1.0));
    float exitD = dot(exitNormal, hitPos);

    uint begin = cellNeighborOffsets[cellID];
    uint end = min(cellNeighborOffsets[cellID + 1u], uint(cellNeighbors.length()));

    for (uint i = begin; i < end; ++i) {
        uint neighborID = cellNeighbors[i];
        if (neighborID == exitNeighborID) continue;

        vec3 planeNormal, midpoint;
        if (!seedBisectorPlane(cellPos, neighborID, planeNormal, midpoint)) continue;

        vec3 lineDir = cross(exitNormal, planeNormal);
        float denom = dot(lineDir, lineDir);
        if (denom < 1e-6) continue;

        float planeD = dot(planeNormal, midpoint);
        vec3 linePoint = (cross(planeNormal, lineDir) * exitD + cross(lineDir, exitNormal) * planeD) / denom;
        vec3 lineNormalOnWall = safeNormalize(cross(lineDir, exitNormal), planeNormal);
        float lineDist = abs(dot(hitPos - linePoint, lineNormalOnWall));

        float invInteriorWidth = 1.0 / max(INTERIOR_EDGE_WIDTH * pc.canonicalToWorldScale, 1e-6);
        float dx = abs(dot(dHitPosDx, lineNormalOnWall));
        float dy = abs(dot(dHitPosDy, lineNormalOnWall));
        vec2 texDx = vec2(dx * invInteriorWidth, 0.0);
        vec2 texDy = vec2(dy * invInteriorWidth, 0.0);
        vec4 lineTex = textureGrad(
            wireframe,
            vec2(clamp(lineDist * invInteriorWidth, 0.0, 1.0), 0.5),
            texDx,
            texDy);
        edgeMask = max(edgeMask, lineTex.a);
    }
    return edgeMask;
}

void main() {
    vec3 dPosDx = dFdx(vWorldPosition);
    vec3 dPosDy = dFdy(vWorldPosition);
    vec3 viewRayWorld = worldSpaceViewRay(vWorldPosition);
    vec3 surfaceNormal = safeNormalize(
        cross(dPosDy, dPosDx), vec3(0.0, 0.0, 1.0));
    if (dot(surfaceNormal, -viewRayWorld) < 0.0) {
        surfaceNormal = -surfaceNormal;
    }

    uint bestCellID = vCellId;
    if (bestCellID >= seeds.length() ||
        bestCellID >= cellNeighborOffsets.length() ||
        bestCellID + 1u >= cellNeighborOffsets.length()) {
        writeVoronoiSurface(vec3(1.0, 0.0, 0.0), surfaceNormal);
        return;
    }

    vec3 samplePos = vWorldPosition;
    vec3 bestPos = seeds[bestCellID].xyz;
    float hintSeedDist = length(samplePos - bestPos);

    float minBoundaryDist = 3.402823466e+38;
    float exitPlaneDepth = 3.402823466e+38;
    vec3 exitPlaneNormal = vec3(0.0);
    uint exitPlaneNeighborID = 0xFFFFFFFF;
    uint bestCompetitorID = bestCellID;

    uint begin = cellNeighborOffsets[bestCellID];
    uint end = min(cellNeighborOffsets[bestCellID + 1u], uint(cellNeighbors.length()));
    for (uint i = begin; i < end; ++i) {
        uint neighborID = cellNeighbors[i];

        vec3 planeNormal, midpoint;
        if (!seedBisectorPlane(bestPos, neighborID, planeNormal, midpoint)) continue;

        float boundaryDist = dot(planeNormal, samplePos - midpoint);
        float rayRate = dot(planeNormal, viewRayWorld);
        if (rayRate < -1e-5) {
            float exitT = max(boundaryDist, 0.0) / -rayRate;
            if (exitT < exitPlaneDepth) {
                exitPlaneDepth = exitT;
                exitPlaneNormal = planeNormal;
                exitPlaneNeighborID = neighborID;
            }
        }

        float absBoundaryDist = abs(boundaryDist);
        if (absBoundaryDist < minBoundaryDist) {
            minBoundaryDist = absBoundaryDist;
            bestCompetitorID = neighborID;
        }
    }

    vec3 cellColor = paletteColor(bestCellID);
    vec3 depthShadedColor = applyExitPlaneShading(cellColor, exitPlaneDepth, exitPlaneNormal, hintSeedDist, viewRayWorld);

    float invW = 1.0 / max(WIRE_DIST_WIDTH * pc.canonicalToWorldScale, 1e-6);
    vec3 competitorPos = seeds[bestCompetitorID].xyz;
    vec3 boundaryNormal = safeNormalize(bestPos - competitorPos, vec3(0.0, 0.0, 1.0));

    float dx = abs(dot(boundaryNormal, dPosDx));
    float dy = abs(dot(boundaryNormal, dPosDy));
    vec2 gradX = vec2(dx * invW, 0.0);
    vec2 gradY = vec2(dy * invW, 0.0);

    float u = clamp(minBoundaryDist * invW, 0.0, 1.0);
    vec4 boundaryWire = textureGrad(wireframe, vec2(min(u, 0.5), 0.5), gradX, gradY);

    if (exitPlaneDepth < 1e30) {
        vec3 hitPos = samplePos + viewRayWorld * exitPlaneDepth;
        vec3 dHitPosDx = dFdx(hitPos);
        vec3 dHitPosDy = dFdy(hitPos);
        float wallEdge = interiorWallEdgeMask(bestCellID, exitPlaneNeighborID, bestPos, exitPlaneNormal, hitPos, dHitPosDx, dHitPosDy);
        wallEdge *= 1.0 - boundaryWire.a;
        depthShadedColor = mix(depthShadedColor, depthShadedColor * 0.28, wallEdge * INTERIOR_EDGE_STRENGTH);
    }

    vec3 albedo = applyWireMask(depthShadedColor, boundaryWire.a);
    writeVoronoiSurface(albedo, surfaceNormal);
}
