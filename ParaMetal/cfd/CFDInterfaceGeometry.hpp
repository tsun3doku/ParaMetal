#pragma once

#include "CFDGpuStructs.hpp"
#include <cstdint>
#include <cuda_runtime.h>
#include <glm/glm.hpp>

namespace cfd {
struct CFDInterfaceVertex {
  glm::vec3 position{0.0f};
  glm::vec3 color{0.0f};
};
static_assert(sizeof(CFDInterfaceVertex) == 24);

bool buildCFDInterfaceMeshCuda(
    const CFDBoundaryFaceGpu *boundaryFaces,
    const uint32_t *boundarySourceFaces, uint32_t boundaryFaceCount,
    const uint32_t *faceLoopOffsets, const uint32_t *loopVertexOffsets,
    const glm::dvec3 *loopVertices, uint32_t faceCount, uint32_t loopCount,
    uint32_t loopVertexCount, uint32_t embeddedWallBoundary,
    CFDInterfaceVertex *vertices, uint32_t vertexCapacity,
    uint32_t *outVertexCount, cudaStream_t stream = nullptr);
} // namespace cfd
