#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <glm/glm.hpp>

namespace cfd {

struct CFDSliceVertex {
    glm::vec3 position{0.0f};
    uint32_t fluidNode = 0;
};
static_assert(sizeof(CFDSliceVertex) == 16, "CFDSliceVertex vertex stride must be 16 bytes");

bool buildCFDSliceMeshCuda(
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    const glm::dvec3* faceAreaVectorA,
    const glm::dvec3* faceAreaVectorB,
    const uint32_t* faceLoopOffsets,
    const uint32_t* loopVertexOffsets,
    const glm::dvec3* loopVertices,
    const uint32_t* fragmentToSpaceIndex,
    uint32_t fragmentCount,
    uint32_t fluidNodeCount,
    uint32_t faceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    uint32_t axis,
    double coordinate,
    double domainScale,
    CFDSliceVertex* triangleVertices,
    uint32_t triangleCapacity,
    uint32_t* outTriangleCount,
    CFDSliceVertex* perimeterVertices,
    uint32_t perimeterCapacity,
    uint32_t* outPerimeterCount,
    cudaStream_t stream,
    bool capacityOnly = false);

bool queryCFDSliceMeshCapacityCuda(
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    const glm::dvec3* faceAreaVectorA,
    const glm::dvec3* faceAreaVectorB,
    const uint32_t* faceLoopOffsets,
    const uint32_t* loopVertexOffsets,
    const glm::dvec3* loopVertices,
    const uint32_t* fragmentToSpaceIndex,
    uint32_t fragmentCount,
    uint32_t fluidNodeCount,
    uint32_t faceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    uint32_t axis,
    double coordinate,
    double domainScale,
    uint32_t* triangleCapacity,
    uint32_t* lineCapacity,
    cudaStream_t stream);

} // namespace cfd
