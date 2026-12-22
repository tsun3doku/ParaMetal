#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "../cuda/GMLS.cuh"

namespace cfd {

struct CFDSliceVertex {
    glm::vec3 position{0.0f};
    uint32_t vertexId = 0;
};
static_assert(sizeof(CFDSliceVertex) == 16, "CFDSliceVertex vertex stride must be 16 bytes");

inline constexpr uint32_t SliceGMLSSupportTarget = 24u;
static_assert(SliceGMLSSupportTarget <= gmls::MaxSupport);

struct CFDSliceMeshInput {
    const uint32_t* faceFragmentA = nullptr;
    const uint32_t* faceFragmentB = nullptr;
    const glm::dvec3* faceAreaVector = nullptr;
    const uint32_t* faceLoopOffsets = nullptr;
    const uint32_t* loopVertexOffsets = nullptr;
    const glm::dvec3* loopVertices = nullptr;
    const uint32_t* fragmentToSpaceIndex = nullptr;
    const glm::vec4* nodeCentroids = nullptr;
    const uint2* faceCells = nullptr;
    const uint32_t* cellIncidenceOffsets = nullptr;
    const uint32_t* cellIncidenceFaces = nullptr;
    uint32_t flowFaceCount = 0;
    uint32_t fragmentCount = 0;
    uint32_t fluidNodeCount = 0;
    uint32_t faceCount = 0;
    uint32_t loopCount = 0;
    uint32_t loopVertexCount = 0;
    uint32_t axis = 0;
    double coordinate = 0.0;
    double domainScale = 0.0;
};

struct CFDSliceMeshCapacities {
    uint32_t triangleVertexCapacity = 0;
    uint32_t lineVertexCapacity = 0;
    uint32_t sharedVertexCapacity = 0;
    uint32_t vertexNodeOffsetCapacity = 0;
    uint32_t vertexWeightCapacity = 0;
};

struct CFDSliceMeshOutput {
    CFDSliceVertex* triangleVertices = nullptr;
    uint32_t triangleCapacity = 0;
    uint32_t* outTriangleCount = nullptr;
    CFDSliceVertex* perimeterVertices = nullptr;
    uint32_t perimeterCapacity = 0;
    uint32_t* outPerimeterCount = nullptr;
    uint32_t* vertexNodeOffsets = nullptr;
    uint32_t vertexNodeOffsetCapacity = 0;
    gmls::GMLSValueWeight* vertexWeights = nullptr;
    uint32_t vertexWeightCapacity = 0;
    uint32_t* outSharedVertexCount = nullptr;
    uint32_t* outSupportCount = nullptr;
};

class CFDSliceMeshWorkspace {
public:
    CFDSliceMeshWorkspace();
    ~CFDSliceMeshWorkspace();

    CFDSliceMeshWorkspace(const CFDSliceMeshWorkspace&) = delete;
    CFDSliceMeshWorkspace& operator=(const CFDSliceMeshWorkspace&) = delete;

    bool prepare(
        const CFDSliceMeshInput& input,
        CFDSliceMeshCapacities& capacities,
        cudaStream_t stream = nullptr);

    bool emitMesh(
        const CFDSliceMeshOutput& output,
        cudaStream_t stream = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace cfd

