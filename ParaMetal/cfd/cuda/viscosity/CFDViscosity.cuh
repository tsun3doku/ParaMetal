#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include <glm/glm.hpp>

#include "../../CFDBoundaryConditions.hpp"
#include "../../CFDGpuStructs.hpp"

namespace cfd::viscosity {

void launchBuildViscousRates(
    uint32_t cellCount,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* faceCells,
    const float4* faceAreaVectors,
    const CFDBoundaryFaceGpu* boundaryFaces,
    const BoundaryConditionGpu* boundaryConditions,
    uint32_t boundaryConditionCount,
    const glm::vec4* cellCentroids,
    const float* cellVolumes,
    const uint32_t* incidenceOffsets,
    const uint32_t* incidenceFaces,
    float* cellRate,
    uint32_t* diagnostics,
    cudaStream_t stream);

} // namespace cfd::viscosity
