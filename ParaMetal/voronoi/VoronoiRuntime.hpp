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
    bool setDomainMetadata(
        const glm::vec3& domainMin,
        const glm::vec3& domainMax,
        const glm::vec3& gridMin,
        const glm::ivec3& gridDim,
        float gridSpacing);
    void publishTopology(VoronoiProduct& product) const;

    const std::vector<uint32_t>& getGlobalRemeshRuntimeModelIds() const { return inGlobalRemeshRuntimeModelIds; }
    const std::vector<std::vector<glm::vec3>>& getGlobalRemeshPositions() const { return inGlobalRemeshPositions; }
    const std::vector<std::vector<uint32_t>>& getGlobalRemeshTriangleIndices() const { return inGlobalRemeshTriangleIndices; }
    const std::vector<std::vector<glm::vec3>>& getGlobalRemeshSurfacePositions() const { return inGlobalRemeshSurfacePositions; }
    const std::vector<std::vector<uint32_t>>& getGlobalRemeshSurfaceTriangleIndices() const { return inGlobalRemeshSurfaceTriangleIndices; }
    const std::vector<std::vector<uint32_t>>& getGlobalRemeshSurfaceVertexLocationTypes() const { return inGlobalRemeshSurfaceVertexLocationTypes; }
    const std::vector<std::vector<uint32_t>>& getGlobalRemeshSurfaceVertexElementIds() const { return inGlobalRemeshSurfaceVertexElementIds; }
    const std::vector<std::vector<glm::vec3>>& getGlobalRemeshSurfaceVertexBaryCoords() const { return inGlobalRemeshSurfaceVertexBaryCoords; }
    float getGlobalVolumePadding() const { return inGlobalVolumePadding; }

    std::vector<glm::vec4>& getSeedPositions() { return inSeedPositions; }
    const std::vector<glm::vec4>& getSeedPositions() const { return inSeedPositions; }
    const std::array<glm::vec3, 8>& getPointDomainCorners() const { return inPointDomainCorners; }

    void clearGeometry();
    void setParams(int inVoxelResolution);
    int getVoxelResolution() const { return inVoxelResolution; }
    int getLloydIterations() const { return inLloydIterations; }
    float getLloydVolumeThreshold() const { return inLloydVolumeThreshold; }
    float getLloydDamping() const { return inLloydDamping; }
    float getContactRange() const { return inContactRange; }
    void setLloydParams(int iterations, float volumeThreshold, float damping);
    void setContactRange(float range);
    void markReady();

    void setSeedPositions(
        const std::vector<glm::vec4>& positions,
        const std::array<glm::vec3, 8>& domainCorners);
    void setGlobalGeometry(
        const std::vector<uint32_t>& runtimeModelIds,
        const std::vector<std::vector<glm::vec3>>& positions,
        const std::vector<std::vector<uint32_t>>& triangleIndices,
        const std::vector<std::vector<glm::vec3>>& surfacePositions,
        const std::vector<std::vector<uint32_t>>& surfaceTriangleIndices,
        const std::vector<std::vector<uint32_t>>& surfaceVertexLocationTypes,
        const std::vector<std::vector<uint32_t>>& surfaceVertexElementIds,
        const std::vector<std::vector<glm::vec3>>& surfaceVertexBaryCoords,
        float volumePadding);

    void cleanup();

private:
    void invalidateMaterialization();
    void clearMaterializedTopology();


    glm::vec3 outDomainMin{0.0f};
    glm::vec3 outDomainMax{0.0f};
    glm::vec3 outVolumeGridMin{0.0f};
    glm::ivec3 outVolumeGridDim{0, 0, 0};
    float outVolumeGridCellSize = 0.0f;
    std::array<glm::vec3, 8> outDomainCorners{};

    int inVoxelResolution = 128;
    int inLloydIterations = int(voronoi::DefaultLloydIterations);
    float inLloydVolumeThreshold = voronoi::DefaultLloydVolumeThresholdFraction;
    float inLloydDamping = voronoi::DefaultLloydDamping;
    float inContactRange = voronoi::DefaultContactRange;

    std::vector<glm::vec4> inSeedPositions;
    std::array<glm::vec3, 8> inPointDomainCorners{};
    std::vector<uint32_t> inGlobalRemeshRuntimeModelIds;
    std::vector<std::vector<glm::vec3>> inGlobalRemeshPositions;
    std::vector<std::vector<uint32_t>> inGlobalRemeshTriangleIndices;
    std::vector<std::vector<glm::vec3>> inGlobalRemeshSurfacePositions;
    std::vector<std::vector<uint32_t>> inGlobalRemeshSurfaceTriangleIndices;
    std::vector<std::vector<uint32_t>> inGlobalRemeshSurfaceVertexLocationTypes;
    std::vector<std::vector<uint32_t>> inGlobalRemeshSurfaceVertexElementIds;
    std::vector<std::vector<glm::vec3>> inGlobalRemeshSurfaceVertexBaryCoords;
    float inGlobalVolumePadding = 0.0f;

    bool voronoiReady = false;
};
