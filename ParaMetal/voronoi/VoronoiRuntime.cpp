#include "VoronoiRuntime.hpp"

#include "runtime/RuntimeProducts.hpp"

#include <cmath>

void VoronoiRuntime::clearMaterializedTopology() {
    outDomainMin = glm::vec3(0.0f);
    outDomainMax = glm::vec3(0.0f);
    outVolumeGridMin = glm::vec3(0.0f);
    outVolumeGridDim = glm::ivec3(0);
    outVolumeGridCellSize = 0.0f;
}

void VoronoiRuntime::setDomainMetadata(
    const glm::vec3& domainMin,
    const glm::vec3& domainMax,
    const glm::vec3& gridMin,
    const glm::ivec3& gridDim,
    float gridSpacing) {
    clearMaterializedTopology();
    outDomainMin = domainMin;
    outDomainMax = domainMax;
    outVolumeGridMin = gridMin;
    outVolumeGridDim = gridDim;
    outVolumeGridCellSize = gridSpacing;
}

void VoronoiRuntime::publishTopology(VoronoiProduct& product) const {
    product.domainBoundsMin = outDomainMin;
    product.domainBoundsMax = outDomainMax;
    product.volumeGridMin = outVolumeGridMin;
    product.volumeGridDim = outVolumeGridDim;
    product.volumeGridCellSize = outVolumeGridCellSize;
}

void VoronoiRuntime::invalidateMaterialization() {
    voronoiReady = false;
    inSeedPositions.clear();
    inDomainPositions.clear();
    inDomainTriangleIndices.clear();
    inEmbeddedRuntimeModelIds.clear();
    inEmbeddedPositions.clear();
    inEmbeddedTriangleIndices.clear();
    inEmbeddedIntrinsicPositions.clear();
    inEmbeddedIntrinsicVertexLocationTypes.clear();
    inEmbeddedIntrinsicVertexElementIds.clear();
    inEmbeddedIntrinsicVertexBaryCoords.clear();
    inVolumePadding = 0.0f;
    clearMaterializedTopology();
}

void VoronoiRuntime::setSeedPositions(const std::vector<glm::vec4>& positions) {
    inSeedPositions = positions;
}

void VoronoiRuntime::setDomainGeometry(
    const std::vector<glm::vec3>& positions,
    const std::vector<uint32_t>& triangleIndices) {
    inDomainPositions = positions;
    inDomainTriangleIndices = triangleIndices;
    voronoiReady = false;
}

void VoronoiRuntime::setEmbeddedGeometry(
    const std::vector<uint32_t>& runtimeModelIds,
    const std::vector<std::vector<glm::vec3>>& positions,
    const std::vector<std::vector<uint32_t>>& triangleIndices,
    const std::vector<std::vector<glm::vec3>>& intrinsicPositions,
    const std::vector<std::vector<uint32_t>>& surfaceVertexLocationTypes,
    const std::vector<std::vector<uint32_t>>& surfaceVertexElementIds,
    const std::vector<std::vector<glm::vec3>>& surfaceVertexBaryCoords,
    float volumePadding) {
    inEmbeddedRuntimeModelIds = runtimeModelIds;
    inEmbeddedPositions = positions;
    inEmbeddedTriangleIndices = triangleIndices;
    inEmbeddedIntrinsicPositions = intrinsicPositions;
    inEmbeddedIntrinsicVertexLocationTypes = surfaceVertexLocationTypes;
    inEmbeddedIntrinsicVertexElementIds = surfaceVertexElementIds;
    inEmbeddedIntrinsicVertexBaryCoords = surfaceVertexBaryCoords;
    inVolumePadding = volumePadding;
    voronoiReady = false;
}

void VoronoiRuntime::setParams(int updatedVoxelResolution) {
    if (inVoxelResolution == updatedVoxelResolution) {
        return;
    }

    inVoxelResolution = updatedVoxelResolution;
    invalidateMaterialization();
}

void VoronoiRuntime::setLloydParams(
    int iterations,
    float volumeThreshold,
    float damping) {
    const int nextIterations = iterations < 0 ? 0 : iterations;
    const float nextThreshold =
        volumeThreshold > 0.0f && std::isfinite(volumeThreshold)
            ? volumeThreshold
            : voronoi::DefaultLloydVolumeThresholdFraction;
    const float nextDamping =
        damping > 0.0f && damping <= 1.0f && std::isfinite(damping)
            ? damping
            : voronoi::DefaultLloydDamping;
    if (inLloydIterations == nextIterations &&
        inLloydVolumeThreshold == nextThreshold &&
        inLloydDamping == nextDamping) {
        return;
    }

    inLloydIterations = nextIterations;
    inLloydVolumeThreshold = nextThreshold;
    inLloydDamping = nextDamping;
    invalidateMaterialization();
}

void VoronoiRuntime::setContactRange(float range) {
    const float nextRange =
        range > 0.0f && std::isfinite(range)
            ? range
            : voronoi::DefaultContactRange;
    if (inContactRange == nextRange) {
        return;
    }

    inContactRange = nextRange;
    invalidateMaterialization();
}

void VoronoiRuntime::markReady() {
    voronoiReady = true;
}
