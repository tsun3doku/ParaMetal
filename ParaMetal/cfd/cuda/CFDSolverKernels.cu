#include "CFDSolverKernels.cuh"

#include <cmath>

namespace cfd::fluidkernels {

constexpr uint32_t BlockSize = 256u;

namespace {

__global__ void initializeVelocityKernel(
    uint32_t nodeCount,
    glm::vec4 value,
    glm::vec4* __restrict__ velocity) {
    const uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodeCount) return;
    velocity[node] = value;
}

__global__ void initializeFaceFluxKernel(
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* __restrict__ faceCells,
    const float4* __restrict__ faceAreaVectors,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    uint32_t boundaryConditionCount,
    const glm::vec4* __restrict__ velocity,
    float* __restrict__ faceFlux) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < faceCount) {
        const uint2 cells = faceCells[index];
        const float4 area = faceAreaVectors[index];
        const glm::vec4& a = velocity[cells.x];
        const glm::vec4& b = velocity[cells.y];
        faceFlux[index] = 0.5f * (
            a.x * area.x + a.y * area.y + a.z * area.z +
            b.x * area.x + b.y * area.y + b.z * area.z);
        return;
    }
    const uint32_t boundaryIndex = index - faceCount;
    if (boundaryIndex >= boundaryFaceCount) return;
    const CFDBoundaryFaceGpu& boundary = boundaryFaces[boundaryIndex];
    const uint32_t conditionIndex = boundary.boundaryCondition;
    float flux = 0.0f;
    if (conditionIndex < boundaryConditionCount) {
        const BoundaryConditionGpu& condition = boundaryConditions[conditionIndex];
        if (condition.type == BoundaryTypeVelocityInlet) {
            flux = condition.velocity.x * boundary.areaVector.x +
                   condition.velocity.y * boundary.areaVector.y +
                   condition.velocity.z * boundary.areaVector.z;
        } else if (condition.type == BoundaryTypePressureOutlet) {
            const glm::vec4& cellVelocity = velocity[boundary.cell];
            flux = cellVelocity.x * boundary.areaVector.x +  cellVelocity.y * boundary.areaVector.y + cellVelocity.z * boundary.areaVector.z;
        }
    }
    faceFlux[faceCount + boundaryIndex] = flux;
}

__global__ void publishVelocityGradientsKernel(
    uint32_t nodeCount,
    const ReconCellGeometry* __restrict__ geometry,
    const float* __restrict__ coefficients,
    float4* __restrict__ gradients) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= nodeCount) return;
    const double h = geometry[cell].h;
    if (!(h > 0.0) || !isfinite(h)) {
        for (uint32_t component = 0u; component < 3u; ++component) {
            gradients[size_t(cell) * 3u + component] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
    const double invH = 1.0 / h;
    for (uint32_t component = 0u; component < 3u; ++component) {
        const float* coefficient = coefficients + (size_t(cell) * 3u + component) * ReconQuadraticUnknownCount;
        gradients[size_t(cell) * 3u + component] = make_float4(
            float(double(coefficient[0]) * invH),
            float(double(coefficient[1]) * invH),
            float(double(coefficient[2]) * invH), 0.0f);
    }
}

__global__ void publishFaceFluxKernel(
    uint32_t count,
    const uint32_t* __restrict__ globalIndex,
    const float* __restrict__ source,
    float* __restrict__ destination) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const uint32_t global = globalIndex[index];
    if (global != UINT32_MAX) destination[global] = source[index];
}

__global__ void publishVelocityKernel(
    uint32_t nodeCount,
    const glm::vec4* __restrict__ source,
    glm::vec4* __restrict__ destination) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nodeCount) return;
    destination[index] = source[index];
}

} // namespace

void launchInitializeVelocity(
    uint32_t nodeCount,
    const glm::vec4& value,
    glm::vec4* velocity,
    cudaStream_t stream) {
    if (nodeCount == 0u || velocity == nullptr) return;
    const uint32_t blocks = (nodeCount + BlockSize - 1u) / BlockSize;
    initializeVelocityKernel<<<blocks, BlockSize, 0, stream>>>(nodeCount, value, velocity);
}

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
    cudaStream_t stream) {
    if (faceCount == 0u || faceCells == nullptr ||
        faceAreaVectors == nullptr || boundaryFaces == nullptr ||
        boundaryConditions == nullptr || velocity == nullptr ||
        faceFlux == nullptr ||
        (boundaryFaceCount > 0u && boundaryConditionCount == 0u)) {
        return;
    }
    const uint32_t total = faceCount + boundaryFaceCount;
    const uint32_t blocks = (total + BlockSize - 1u) / BlockSize;
    initializeFaceFluxKernel<<<blocks, BlockSize, 0, stream>>>(
        faceCount, boundaryFaceCount, faceCells, faceAreaVectors,
        boundaryFaces, boundaryConditions, boundaryConditionCount, velocity,
        faceFlux);
}

void publishVelocityGradients(
    uint32_t nodeCount,
    const ReconCellGeometry* geometry,
    const float* coefficients,
    float4* gradients,
    cudaStream_t stream) {
    if (nodeCount == 0u || geometry == nullptr || coefficients == nullptr ||
        gradients == nullptr) {
        return;
    }
    const uint32_t blocks = (nodeCount + BlockSize - 1u) / BlockSize;
    publishVelocityGradientsKernel<<<blocks, BlockSize, 0, stream>>>(nodeCount, geometry, coefficients, gradients);
}

void publishFaceFluxes(
    uint32_t count,
    const uint32_t* globalIndex,
    const float* source,
    float* destination,
    cudaStream_t stream) {
    if (count == 0u || globalIndex == nullptr || source == nullptr ||
        destination == nullptr) {
        return;
    }
    const uint32_t blocks = (count + BlockSize - 1u) / BlockSize;
    publishFaceFluxKernel<<<blocks, BlockSize, 0, stream>>>(count, globalIndex, source, destination);
}

void publishVelocity(
    uint32_t nodeCount,
    const glm::vec4* source,
    glm::vec4* destination,
    cudaStream_t stream) {
    if (nodeCount == 0u || source == nullptr || destination == nullptr) return;
    const uint32_t blocks = (nodeCount + BlockSize - 1u) / BlockSize;
    publishVelocityKernel<<<blocks, BlockSize, 0, stream>>>(nodeCount, source, destination);
}

} // namespace cfd::fluidkernels
