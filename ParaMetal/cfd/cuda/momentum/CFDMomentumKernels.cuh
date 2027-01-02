#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include <glm/glm.hpp>

#include "../../../cuda/CudaMath.cuh"
#include "../../CFDBoundaryConditions.hpp"
#include "../../CFDGpuStructs.hpp"
#include "../../CFDReconstruction.hpp"

namespace cfd::momentumKernels {

enum class MomentumFluxMode : uint32_t {
    Upwind = 0u,
    Central = 1u,
};

void launchMomentumFluxes(
    MomentumFluxMode mode,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* faceCells,
    const float4* faceAreaVectors,
    const float4* viscousFaceGeometry,
    const CFDBoundaryFaceGpu* boundaryFaces,
    const BoundaryConditionGpu* boundaryConditions,
    uint32_t boundaryConditionCount,
    const float4* cellGradients,
    const float* coefficients,
    const glm::vec4* cellAverages,
    const float* faceConvectiveMoments,
    float viscosity,
    const float* faceFlux,
    float4* faceMomentumFlux,
    uint32_t* error,
    cudaStream_t stream);

} // namespace cfd::momentumKernels
