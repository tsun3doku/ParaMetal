#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include <glm/glm.hpp>
#include "VoronoiConfig.hpp"
#include "VoronoiGpuStructs.hpp"

struct VoronoiProduct;

namespace voronoi {
struct RVDResult;
}

class VoronoiRuntime {
public:
    bool isReady() const { return voronoiReady; }
    void setDomainMetadata(
        const glm::vec3& domainMin,
        const glm::vec3& domainMax,
        const glm::vec3& gridMin,
        const glm::ivec3& gridDim,
        float gridSpacing);
    void publishTopology(VoronoiProduct& product) const;

    const std::vector<uint32_t>& getEmbeddedRuntimeModelIds() const { return inEmbeddedRuntimeModelIds; }
    const std::vector<std::vector<glm::vec3>>& getEmbeddedPositions() const { return inEmbeddedPositions; }
    const std::vector<std::vector<uint32_t>>& getEmbeddedTriangleIndices() const { return inEmbeddedTriangleIndices; }
    const std::vector<std::vector<glm::vec3>>& getEmbeddedIntrinsicPositions() const { return inEmbeddedIntrinsicPositions; }
    const std::vector<std::vector<uint32_t>>& getEmbeddedIntrinsicVertexLocationTypes() const { return inEmbeddedIntrinsicVertexLocationTypes; }
    const std::vector<std::vector<uint32_t>>& getEmbeddedIntrinsicVertexElementIds() const { return inEmbeddedIntrinsicVertexElementIds; }
    const std::vector<std::vector<glm::vec3>>& getEmbeddedIntrinsicVertexBaryCoords() const { return inEmbeddedIntrinsicVertexBaryCoords; }
    float getVolumePadding() const { return inVolumePadding; }
    const std::vector<glm::vec3>& getDomainPositions() const { return inDomainPositions; }
    const std::vector<uint32_t>& getDomainTriangleIndices() const { return inDomainTriangleIndices; }

    const std::vector<glm::vec4>& getSeedPositions() const { return inSeedPositions; }

    void setParams(int inVoxelResolution);
    int getVoxelResolution() const { return inVoxelResolution; }
    int getLloydIterations() const { return inLloydIterations; }
    float getLloydVolumeThreshold() const { return inLloydVolumeThreshold; }
    float getLloydDamping() const { return inLloydDamping; }
    float getContactRange() const { return inContactRange; }
    void setLloydParams(int iterations, float volumeThreshold, float damping);
    void setContactRange(float range);
    void markReady();

    void setSeedPositions(const std::vector<glm::vec4>& positions);
    void setDomainGeometry(const std::vector<glm::vec3>& positions, const std::vector<uint32_t>& triangleIndices);
    void setEmbeddedGeometry(
        const std::vector<uint32_t>& runtimeModelIds,
        const std::vector<std::vector<glm::vec3>>& positions,
        const std::vector<std::vector<uint32_t>>& triangleIndices,
        const std::vector<std::vector<glm::vec3>>& intrinsicPositions,
        const std::vector<std::vector<uint32_t>>& surfaceVertexLocationTypes,
        const std::vector<std::vector<uint32_t>>& surfaceVertexElementIds,
        const std::vector<std::vector<glm::vec3>>& surfaceVertexBaryCoords,
        float volumePadding);

private:
    void invalidateMaterialization();
    void clearMaterializedTopology();


    glm::vec3 outDomainMin{0.0f};
    glm::vec3 outDomainMax{0.0f};
    glm::vec3 outVolumeGridMin{0.0f};
    glm::ivec3 outVolumeGridDim{0, 0, 0};
    float outVolumeGridCellSize = 0.0f;

    int inVoxelResolution = 128;
    int inLloydIterations = int(voronoi::DefaultLloydIterations);
    float inLloydVolumeThreshold = voronoi::DefaultLloydVolumeThresholdFraction;
    float inLloydDamping = voronoi::DefaultLloydDamping;
    float inContactRange = voronoi::DefaultContactRange;

    std::vector<glm::vec4> inSeedPositions;
    std::vector<glm::vec3> inDomainPositions;
    std::vector<uint32_t> inDomainTriangleIndices;
    std::vector<uint32_t> inEmbeddedRuntimeModelIds;
    std::vector<std::vector<glm::vec3>> inEmbeddedPositions;
    std::vector<std::vector<uint32_t>> inEmbeddedTriangleIndices;
    std::vector<std::vector<glm::vec3>> inEmbeddedIntrinsicPositions;
    std::vector<std::vector<uint32_t>> inEmbeddedIntrinsicVertexLocationTypes;
    std::vector<std::vector<uint32_t>> inEmbeddedIntrinsicVertexElementIds;
    std::vector<std::vector<glm::vec3>> inEmbeddedIntrinsicVertexBaryCoords;
    float inVolumePadding = 0.0f;

    bool voronoiReady = false;
};
