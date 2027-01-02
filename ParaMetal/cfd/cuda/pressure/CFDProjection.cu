#include "../../CFDSolver.hpp"

#include <algorithm>
#include <cmath>

#include "../../../cuda/CudaCheck.cuh"
#include "../../../cuda/CudaMath.cuh"
#include "../momentum/CFDMomentumKernels.cuh"

namespace cfd::projection {

constexpr uint32_t BlockSize = 256u;
constexpr uint32_t MaxSharedComponents = 256u;

constexpr float ValidationRelativeFloor = 1.0e-6f;
constexpr float CompatibilityTolerance = 1.0e-5f;

__global__ void zeroGaugeRhsKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ gaugeMask,
    float* __restrict__ rhs) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    if (gaugeMask[cell] != 0u) rhs[cell] = 0.0f;
}

__global__ void accumulateComponentRhsKernel(
    uint32_t cellCount,
    uint32_t componentCount,
    const uint32_t* __restrict__ components,
    const uint32_t* __restrict__ componentHasOutlet,
    const float* __restrict__ rhs,
    float* __restrict__ componentSum,
    float* __restrict__ componentAbsSum,
    uint32_t* __restrict__ error) {
    extern __shared__ float sharedSums[];
    const uint32_t sharedCount = componentCount <= MaxSharedComponents ? 2u * componentCount : 0u;
    for (uint32_t index = threadIdx.x; index < sharedCount;
         index += blockDim.x) {
        sharedSums[index] = 0.0f;
    }
    __syncthreads();

    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell < cellCount) {
        const float value = rhs[cell];
        const uint32_t component = components[cell];
        const bool valid = isfinite(value) && component < componentCount;
        if (!valid) {
            atomicOr(error, ErrorInvalidOperator);
        } else if (componentHasOutlet[component] == 0u) {
            if (sharedCount != 0u) {
                atomicAdd(&sharedSums[component], value);
                atomicAdd(&sharedSums[componentCount + component],
                          fabsf(value));
            } else {
                atomicAdd(&componentSum[component], value);
                atomicAdd(&componentAbsSum[component], fabsf(value));
            }
        }
    }
    __syncthreads();

    if (sharedCount != 0u) {
        for (uint32_t index = threadIdx.x; index < sharedCount;
             index += blockDim.x) {
            const float value = sharedSums[index];
            if (value == 0.0f) continue;
            if (index < componentCount) {
                atomicAdd(&componentSum[index], value);
            } else {
                atomicAdd(&componentAbsSum[index - componentCount], value);
            }
        }
    }
}

__global__ void checkCompatibilityKernel(
    uint32_t componentCount,
    const uint32_t* __restrict__ componentHasOutlet,
    const float* __restrict__ componentSum,
    const float* __restrict__ componentAbsSum,
    uint32_t* __restrict__ error) {
    const uint32_t component = blockIdx.x * blockDim.x + threadIdx.x;
    if (component >= componentCount) return;
    if (componentHasOutlet[component] != 0u) return;
    const double sum = double(componentSum[component]);
    const double scale = double(componentAbsSum[component]);
    if (!isfinite(sum) || !isfinite(scale) ||
        fabs(sum) > double(CompatibilityTolerance) * (scale + 1.0e-12)) {
        atomicOr(error, ErrorIncompatiblePressure);
    }
}

__global__ void resolveProjectionStatusKernel(
    const cudaPcg::PcgStatus* __restrict__ status,
    const uint32_t* __restrict__ error,
    int* __restrict__ successFlag) {
    *successFlag =
        status->converged != 0 &&
        status->failed == 0 &&
        status->exhausted == 0 &&
        error[0] == 0u;
}

__global__ void compatibleRateRhsKernel(
    uint32_t cellCount,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint32_t* __restrict__ factorOffsets,
    const uint32_t* __restrict__ factorNeighbors,
    const float3* __restrict__ factorHalfAreas,
    const double3* __restrict__ factorOutletAreas,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    uint32_t boundaryConditionCount,
    const glm::vec4* __restrict__ residual,
    const float* __restrict__ cellVolumes,
    float* __restrict__ rhs,
    uint32_t* __restrict__ error) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;

    const double volume = double(cellVolumes[cell]);
    if (!(volume > 0.0) || !isfinite(volume)) {
        atomicOr(error, ErrorInvalidVolume);
        rhs[cell] = 0.0f;
        return;
    }

    const glm::vec4 ui = residual[cell];
    const uint32_t begin = factorOffsets[cell];
    const uint32_t end = factorOffsets[cell + 1u];
    const double3 outlet = factorOutletAreas[cell];

    double divergence =
        double(ui.x) * outlet.x +
        double(ui.y) * outlet.y +
        double(ui.z) * outlet.z;

    for (uint32_t e = begin; e < end; ++e) {
        const glm::vec4 uj = residual[factorNeighbors[e]];
        const float3 area = factorHalfAreas[e];
        divergence +=
            (double(ui.x) + double(uj.x)) * double(area.x) +
            (double(ui.y) + double(uj.y)) * double(area.y) +
            (double(ui.z) + double(uj.z)) * double(area.z);
    }

    const uint32_t boundaryBegin = incidenceOffsets[cell] + (end - begin);
    const uint32_t boundaryEnd = incidenceOffsets[cell + 1u];

    for (uint32_t i = boundaryBegin; i < boundaryEnd; ++i) {
        const uint32_t entry = incidenceFaces[i];
        const uint32_t faceIndex = incidenceFaceIndex(entry);
        if (faceIndex < faceCount ||
            faceIndex - faceCount >= boundaryFaceCount ||
            incidenceIsNegative(entry)) {
            atomicOr(error, ErrorInvalidBoundary);
            continue;
        }

        const CFDBoundaryFaceGpu& boundary = boundaryFaces[faceIndex - faceCount];
        const uint32_t conditionIndex = boundary.boundaryCondition;
        if (conditionIndex >= boundaryConditionCount) {
            atomicOr(error, ErrorInvalidBoundary);
            continue;
        }

        const BoundaryConditionGpu& condition = boundaryConditions[conditionIndex];
        if (condition.type == BoundaryTypeVelocityInlet) {
            divergence +=
                double(condition.velocity.x) * double(boundary.areaVector.x) +
                double(condition.velocity.y) * double(boundary.areaVector.y) +
                double(condition.velocity.z) * double(boundary.areaVector.z);
        }
    }
    rhs[cell] = float(divergence);
}

__global__ void compatibleRateCorrectionKernel(
    uint32_t cellCount,
    const double3* __restrict__ pressureGradient,
    glm::vec4* __restrict__ velocity,
    const int* __restrict__ successFlag) {

    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;

    if (cell >= cellCount || successFlag[0] == 0)
        return;

    const double3 gradient = pressureGradient[cell];
    const glm::vec4 value = velocity[cell];

    velocity[cell] = glm::vec4(
        float(double(value.x) - gradient.x),
        float(double(value.y) - gradient.y),
        float(double(value.z) - gradient.z),
        0.0f);
}

__global__ void compatibleRateFaceFluxKernel(
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* __restrict__ faceCells,
    const float4* __restrict__ faceAreaVectors,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    uint32_t boundaryConditionCount,
    const glm::vec4* __restrict__ projectedResidual,
    float* __restrict__ faceFluxRate,
    uint32_t* __restrict__ error) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < faceCount) {
        const uint2 cells = faceCells[index];
        const float4 area = faceAreaVectors[index];
        const glm::vec4& valueA = projectedResidual[cells.x];
        const glm::vec4& valueB = projectedResidual[cells.y];
        const double flux = 0.5 * (
            double(valueA.x) * double(area.x) +
            double(valueA.y) * double(area.y) +
            double(valueA.z) * double(area.z) +
            double(valueB.x) * double(area.x) +
            double(valueB.y) * double(area.y) +
            double(valueB.z) * double(area.z));
        if (!isfinite(flux)) {
            atomicOr(error, ErrorInvalidFace);
            faceFluxRate[index] = 0.0f;
            return;
        }
        faceFluxRate[index] = float(flux);
        return;
    }
    const uint32_t boundaryIndex = index - faceCount;
    if (boundaryIndex >= boundaryFaceCount) return;
    const uint32_t face = faceCount + boundaryIndex;
    const CFDBoundaryFaceGpu& boundary = boundaryFaces[boundaryIndex];
    const uint32_t conditionIndex = boundary.boundaryCondition;
    if (conditionIndex >= boundaryConditionCount) {
        atomicOr(error, ErrorInvalidBoundary);
        faceFluxRate[face] = 0.0f;
        return;
    }
    const BoundaryConditionGpu& condition = boundaryConditions[conditionIndex];
    if (condition.type != BoundaryTypePressureOutlet) {
        if (condition.type == BoundaryTypeVelocityInlet) {
            const double inletFlux =
                double(condition.velocity.x) * double(boundary.areaVector.x) +
                double(condition.velocity.y) * double(boundary.areaVector.y) +
                double(condition.velocity.z) * double(boundary.areaVector.z);
            if (!isfinite(inletFlux)) {
                atomicOr(error, ErrorInvalidBoundary);
                faceFluxRate[face] = 0.0f;
                return;
            }
            faceFluxRate[face] = float(inletFlux);
            return;
        }
        faceFluxRate[face] = 0.0f;
        return;
    }
    const glm::vec4& value = projectedResidual[boundary.cell];
    const double flux =
        double(value.x) * double(boundary.areaVector.x) +
        double(value.y) * double(boundary.areaVector.y) +
        double(value.z) * double(boundary.areaVector.z);
    if (!isfinite(flux)) {
        atomicOr(error, ErrorInvalidFace);
        faceFluxRate[face] = 0.0f;
        return;
    }
    faceFluxRate[face] = float(flux);
}

__global__ void validateMomentumRateKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const float* __restrict__ faceFluxRate,
    const float* __restrict__ cellVolumes,
    const glm::vec4* __restrict__ projectedResidual,
    uint32_t* __restrict__ error,
    uint32_t* __restrict__ validationError,
    float relativeTolerance,
    int* __restrict__ successFlag) {
    if (successFlag[0] == 0 || error[0] != 0u) {
        if (error[0] != 0u) *successFlag = 0;
        return;
    }
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const glm::vec4 value = projectedResidual[cell];
    if (!isfinite(value.x) || !isfinite(value.y) || !isfinite(value.z)) {
        atomicOr(validationError, ErrorInvalidCellState);
        atomicMin(&validationError[1], cell);
        atomicExch(successFlag, 0);
        return;
    }
    const double volume = double(cellVolumes[cell]);
    if (!(volume > 0.0) || !isfinite(volume)) {
        atomicOr(validationError, ErrorInvalidCellState);
        atomicMin(&validationError[1], cell);
        atomicExch(successFlag, 0);
        return;
    }
    double divergence = 0.0;
    double fluxScale = 0.0;
    const uint32_t begin = incidenceOffsets[cell];
    const uint32_t end = incidenceOffsets[cell + 1u];
    for (uint32_t incidence = begin; incidence < end; ++incidence) {
        const uint32_t entry = incidenceFaces[incidence];
        const uint32_t face = incidenceFaceIndex(entry);
        const double flux = incidenceIsNegative(entry)
            ? -double(faceFluxRate[face])
            : double(faceFluxRate[face]);
        if (!isfinite(flux)) {
            atomicOr(validationError, ErrorInvalidCellState);
            atomicMin(&validationError[1], cell);
            atomicExch(successFlag, 0);
            return;
        }
        divergence += flux;
        fluxScale += fabs(flux);
    }
    const double absoluteFloor = 1.0e-8;
        if (!isfinite(divergence) ||
        fabs(divergence) > double(relativeTolerance) * fluxScale +
                              absoluteFloor) {
        atomicMin(&error[1], cell);
        atomicExch(successFlag, 0);
        atomicOr(validationError, ErrorCellContinuity);
        atomicMin(&validationError[1], cell);
    }
}

} // namespace cfd::projection

namespace cfd {

bool CFDSolver::buildVelocityFaceFlux(
    const glm::vec4* velocity,
    float* faceFlux,
    cudaStream_t stream) {
    if (runtime == nullptr || velocity == nullptr || faceFlux == nullptr ||
        momentum.error.get() == nullptr ||
        boundaryConditionGpu.size() < boundaryConditionCount() ||
        boundaryConditionCount() == 0u) {
        return false;
    }
    const uint32_t faceCount = runtime->flowFaceCount();
    const uint32_t boundaryFaceCount = runtime->flowBoundaryFaceCount();
    const uint32_t totalFaceCount = faceCount + boundaryFaceCount;
    if (totalFaceCount == 0u) return true;
    const uint32_t totalFaceBlocks =
        (totalFaceCount + projection::BlockSize - 1u) /
        projection::BlockSize;
    projection::compatibleRateFaceFluxKernel<<<
        totalFaceBlocks, projection::BlockSize, 0u, stream>>>(
        faceCount, boundaryFaceCount, runtime->faceCellsCuda(), runtime->faceAreaVectorsCuda(),
        runtime->boundaryFacesCuda(), boundaryConditionGpu.get(),
        boundaryConditionCount(),
        velocity, faceFlux, momentum.error.get());
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch velocity face flux");
}

bool CFDSolver::prepareCompatibleVelocityProjection(
    const glm::vec4* velocity,
    cudaStream_t stream) {
    if (runtime == nullptr || velocity == nullptr ||
        pressure.successFlag.get() == nullptr ||
        pressure.error.get() == nullptr || pressure.gaugeMask.get() == nullptr ||
        pressure.b.get() == nullptr || pressure.bSolver.get() == nullptr ||
        pressure.componentRhsSum.get() == nullptr ||
        pressure.componentRhsAbsSum.get() == nullptr ||
        pressure.componentHasOutlet.get() == nullptr ||
        momentum.error.get() == nullptr || !pressure.amg.valid() ||
        boundaryConditionGpu.size() < boundaryConditionCount() ||
        boundaryConditionCount() == 0u) {
        return false;
    }
    const uint32_t cellCount = runtime->getFluidNodeCount();
    const uint32_t faceCount = runtime->flowFaceCount();
    const uint32_t boundaryFaceCount = runtime->flowBoundaryFaceCount();
    if (cellCount == 0u || faceCount == 0u) return false;

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.error.get(), 0, sizeof(uint32_t), stream),
            "clear velocity projection error") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.error.get() + 1u, 0xff, sizeof(uint32_t), stream),
            "reset velocity projection failure cell") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.successFlag.get(), 0, sizeof(int), stream),
            "clear velocity projection gate")) {
        return false;
    }

    const uint32_t cellBlocks =
        (cellCount + projection::BlockSize - 1u) / projection::BlockSize;
    projection::compatibleRateRhsKernel<<<
        cellBlocks, projection::BlockSize, 0u, stream>>>(
        cellCount, faceCount, boundaryFaceCount,
        pressure.factorOffsets.get(),
        pressure.factorNeighbors.get(),
        pressure.factorHalfAreas.get(),
        pressure.factorOutletAreas.get(),
        runtime->incidenceOffsetsCuda(), runtime->incidenceFacesCuda(),
        runtime->boundaryFacesCuda(), boundaryConditionGpu.get(),
        boundaryConditionCount(),
        velocity, runtime->cellVolumesCuda(),
        pressure.b.get(), pressure.error.get());

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.componentRhsSum.get(), 0,
                size_t(pressure.componentCount) * sizeof(float), stream),
            "clear velocity rhs sums") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.componentRhsAbsSum.get(), 0,
                size_t(pressure.componentCount) * sizeof(float), stream),
            "clear velocity rhs absolute sums")) {
        return false;
    }
    const size_t sharedBytes =
        pressure.componentCount <= projection::MaxSharedComponents
            ? 2u * size_t(pressure.componentCount) * sizeof(float)
            : 0u;
    projection::accumulateComponentRhsKernel<<<
        cellBlocks, projection::BlockSize, sharedBytes, stream>>>(
        cellCount, pressure.componentCount, runtime->pressureComponentsCuda(),
        pressure.componentHasOutlet.get(), pressure.b.get(),
        pressure.componentRhsSum.get(), pressure.componentRhsAbsSum.get(),
        pressure.error.get());
    const uint32_t componentBlocks =
        (pressure.componentCount + projection::BlockSize - 1u) /
        projection::BlockSize;
    projection::checkCompatibilityKernel<<<
        componentBlocks, projection::BlockSize, 0u, stream>>>(
        pressure.componentCount, pressure.componentHasOutlet.get(),
        pressure.componentRhsSum.get(), pressure.componentRhsAbsSum.get(),
        pressure.error.get());
    projection::zeroGaugeRhsKernel<<<
        cellBlocks, projection::BlockSize, 0u, stream>>>(
        cellCount, pressure.gaugeMask.get(), pressure.b.get());
    if (!cudaAmg::launchGatherPermute(
            pressure.bSolver.get(), pressure.b.get(),
            pressure.amg.solverToPhysicalCuda(), cellCount, stream)) {
        return false;
    }
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch velocity rhs validation");
}

bool CFDSolver::finishCompatibleVelocityProjection(
    glm::vec4* velocity,
    float* faceFlux,
    cudaStream_t stream) {
    if (runtime == nullptr || velocity == nullptr || faceFlux == nullptr ||
        pressure.compatibleGraphExec == nullptr ||
        pressure.status.get() == nullptr ||
        pressure.successFlag.get() == nullptr ||
        pressure.error.get() == nullptr || pressure.x.get() == nullptr ||
        momentum.error.get() == nullptr ||
        boundaryConditionGpu.size() < boundaryConditionCount() ||
        boundaryConditionCount() == 0u) {
        return false;
    }
    const uint32_t cellCount = runtime->getFluidNodeCount();
    const uint32_t faceCount = runtime->flowFaceCount();
    const uint32_t boundaryFaceCount = runtime->flowBoundaryFaceCount();
    if (cellCount == 0u || faceCount == 0u) return false;

    const uint32_t cellBlocks = (cellCount + projection::BlockSize - 1u) / projection::BlockSize;
    const uint32_t totalFaceCount = faceCount + boundaryFaceCount;
    const uint32_t totalFaceBlocks = (totalFaceCount + projection::BlockSize - 1u) / projection::BlockSize;

    projection::resolveProjectionStatusKernel<<<1u, 1u, 0u, stream>>>(
        pressure.status.get(), pressure.error.get(),
        pressure.successFlag.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "resolve compatible velocity status")) {
        return false;
    }
    projection::compatibleRateCorrectionKernel<<<
        cellBlocks, projection::BlockSize, 0u, stream>>>(
        cellCount, pressure.factorWork.get(),
        velocity, pressure.successFlag.get());
    projection::compatibleRateFaceFluxKernel<<<
        totalFaceBlocks, projection::BlockSize, 0u, stream>>>(
        faceCount, boundaryFaceCount, runtime->faceCellsCuda(), runtime->faceAreaVectorsCuda(),
        runtime->boundaryFacesCuda(), boundaryConditionGpu.get(),
        boundaryConditionCount(),
        velocity, faceFlux, pressure.error.get());
    projection::validateMomentumRateKernel<<<
        cellBlocks, projection::BlockSize, 0u, stream>>>(
        cellCount, runtime->incidenceOffsetsCuda(),
        runtime->incidenceFacesCuda(),
        faceFlux, runtime->cellVolumesCuda(), velocity,
        pressure.error.get(), momentum.error.get(),
        std::max(projection::ValidationRelativeFloor, pressureTolerance * 10.0f),
        pressure.successFlag.get());
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch compatible velocity projection");
}

bool CFDSolver::projectCompatibleVelocity(
    glm::vec4* velocity,
    float* faceFlux,
    cudaStream_t stream) {
    if (pressure.compatibleGraphExec == nullptr) return false;
    if (!prepareCompatibleVelocityProjection(velocity, stream)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(cudaGraphLaunch(pressure.compatibleGraphExec, stream), "launch compatible velocity solve")) {
        return false;
    }
    return finishCompatibleVelocityProjection(velocity, faceFlux, stream);
}
} // namespace cfd
