#include "VoronoiRuntime.hpp"

#include "cuda/RVD.hpp"
#include "runtime/RuntimeProducts.hpp"
#include "util/GeometryUtils.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <utility>

void VoronoiRuntime::clearMaterializedTopology() {
    outDomainMin = glm::vec3(0.0f);
    outDomainMax = glm::vec3(0.0f);
    outVolumeGridMin = glm::vec3(0.0f);
    outVolumeGridDim = glm::ivec3(0);
    outVolumeGridCellSize = 0.0f;
    outDomainCorners = {};
}

bool VoronoiRuntime::setDomainMetadata(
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
    for (uint32_t corner = 0; corner < 8; ++corner) {
        outDomainCorners[corner] = glm::vec3(
            (corner & 1u) ? domainMax.x : domainMin.x,
            (corner & 2u) ? domainMax.y : domainMin.y,
            (corner & 4u) ? domainMax.z : domainMin.z);
    }
    return true;
}

void VoronoiRuntime::publishTopology(VoronoiProduct& product) const {
    product.domainMin = outDomainMin;
    product.domainMax = outDomainMax;
    product.volumeGridMin = outVolumeGridMin;
    product.volumeGridDim = outVolumeGridDim;
    product.volumeGridCellSize = outVolumeGridCellSize;
    product.globalDomainCorners = outDomainCorners;
}

void VoronoiRuntime::invalidateMaterialization() {
    voronoiReady = false;
    inSeedPositions.clear();
    inGlobalRemeshRuntimeModelIds.clear();
    inGlobalRemeshPositions.clear();
    inGlobalRemeshTriangleIndices.clear();
    inGlobalRemeshSurfacePositions.clear();
    inGlobalRemeshSurfaceTriangleIndices.clear();
    inGlobalRemeshSurfaceVertexLocationTypes.clear();
    inGlobalRemeshSurfaceVertexElementIds.clear();
    inGlobalRemeshSurfaceVertexBaryCoords.clear();
    inGlobalVolumePadding = 0.0f;
    clearMaterializedTopology();
}

void VoronoiRuntime::setSeedPositions(
    const std::vector<glm::vec4>& positions,
    const std::array<glm::vec3, 8>& domainCorners) {
    inSeedPositions = positions;
    inPointDomainCorners = domainCorners;
}

void VoronoiRuntime::setGlobalGeometry(
    const std::vector<uint32_t>& runtimeModelIds,
    const std::vector<std::vector<glm::vec3>>& positions,
    const std::vector<std::vector<uint32_t>>& triangleIndices,
    const std::vector<std::vector<glm::vec3>>& surfacePositions,
    const std::vector<std::vector<uint32_t>>& surfaceTriangleIndices,
    const std::vector<std::vector<uint32_t>>& surfaceVertexLocationTypes,
    const std::vector<std::vector<uint32_t>>& surfaceVertexElementIds,
    const std::vector<std::vector<glm::vec3>>& surfaceVertexBaryCoords,
    float volumePadding) {
    inGlobalRemeshRuntimeModelIds = runtimeModelIds;
    inGlobalRemeshPositions = positions;
    inGlobalRemeshTriangleIndices = triangleIndices;
    inGlobalRemeshSurfacePositions = surfacePositions;
    inGlobalRemeshSurfaceTriangleIndices = surfaceTriangleIndices;
    inGlobalRemeshSurfaceVertexLocationTypes = surfaceVertexLocationTypes;
    inGlobalRemeshSurfaceVertexElementIds = surfaceVertexElementIds;
    inGlobalRemeshSurfaceVertexBaryCoords = surfaceVertexBaryCoords;
    inGlobalVolumePadding = volumePadding;
    voronoiReady = false;
}

void VoronoiRuntime::clearGeometry() {
    invalidateMaterialization();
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

void VoronoiRuntime::cleanup() {
    invalidateMaterialization();
}
