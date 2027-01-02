#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include <glm/glm.hpp>

#include "../CFDBoundaryConditions.hpp"
#include "../CFDGpuStructs.hpp"
#include "../CFDReconstruction.hpp"

namespace cfd::fluidkernels {

void launchInitializeVelocity(
    uint32_t nodeCount,
    const glm::vec4& value,
    glm::vec4* velocity,
    cudaStream_t stream);

void launchInitializeFaceFlux(
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* faceCells,
    const float4* faceAreaVectors,
    const CFDBoundaryFaceGpu* boundaryFaces,
    const BoundaryConditionGpu* boundaryConditions,
    uint32_t boundaryConditionCount,
    const glm::vec4* velocity,
    float* faceFlux,
    cudaStream_t stream);

void publishVelocityGradients(
    uint32_t nodeCount,
    const ReconCellGeometry* geometry,
    const float* coefficients,
    float4* gradients,
    cudaStream_t stream);

void publishFaceFluxes(
    uint32_t count,
    const uint32_t* globalIndex,
    const float* source,
    float* destination,
    cudaStream_t stream);

void publishVelocity(
    uint32_t nodeCount,
    const glm::vec4* source,
    glm::vec4* destination,
    cudaStream_t stream);

} // namespace cfd::fluidkernels
