#pragma once

#include "../HeatGpuStructs.hpp"
#include "../../cuda/CudaBuffer.cuh"

#include <cstdint>
#include <cuda_runtime.h>
#include <glm/glm.hpp>

namespace heat::surfaceGmls {

struct ThermalSupportInputs {
    uint32_t runtimeModelId = 0;
    uint32_t fragmentCount = 0;
    uint32_t faceCount = 0;
    uint32_t modelNodeCount = 0;
    uint32_t targetVertexCount = 0;
    const uint32_t* fragmentOwnerModelIds = nullptr;
    const glm::dvec3* fragmentCentroids = nullptr;
    const uint32_t* faceFragmentA = nullptr;
    const uint32_t* faceFragmentB = nullptr;
    const uint32_t* incidenceVertexOffsets = nullptr;
    const uint32_t* incidenceVertexFragments = nullptr;
};

struct ThermalSupportTopology {
    cudaUtils::CudaBuffer<glm::vec4> samplePositions;
    cudaUtils::CudaBuffer<uint32_t> globalCellByLocalNode;
    cudaUtils::CudaBuffer<uint32_t> anchorOffsets;
    cudaUtils::CudaBuffer<uint32_t> anchorIndices;
    cudaUtils::CudaBuffer<uint32_t> adjacencyOffsets;
    cudaUtils::CudaBuffer<uint32_t> adjacencyIndices;
    uint32_t anchorCount = 0;
    uint32_t adjacencyCount = 0;
};

bool buildThermalSupportTopology(
    const ThermalSupportInputs& inputs,
    ThermalSupportTopology& outputs,
    cudaStream_t stream = nullptr);

bool launchSurfaceStencilBuild(
    uint32_t targetCount,
    const uint32_t* supportOffsets,
    const uint32_t* targetStatus,
    GMLSSurfaceStencil* outStencils,
    uint32_t* outFailedCount,
    cudaStream_t stream = nullptr);

} // namespace heat::surfaceGmls
