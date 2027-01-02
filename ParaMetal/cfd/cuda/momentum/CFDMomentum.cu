#include "../../CFDSolver.hpp"
#include "CFDMomentumKernels.cuh"
#include "../CFDSolverKernels.cuh"
#include "../viscosity/CFDViscosity.cuh"

#include "../../../cuda/CudaCheck.cuh"
#include "../../../cuda/CudaMath.cuh"

#include <cmath>

namespace cfd {

constexpr uint32_t BlockSize = 256u;
constexpr uint32_t ResidualLanes = 4u;

static __global__ void accumulateMomentumResidualKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const float4* __restrict__ faceMomentumFlux,
    const float* __restrict__ cellVolumes,
    glm::vec4* __restrict__ residual,
    uint32_t* __restrict__ error) {
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t cell = thread / ResidualLanes;
    const uint32_t lane = thread % ResidualLanes;
    if (cell >= cellCount) return;
    const double volume = double(cellVolumes[cell]);
    if (!(volume > 0.0) || !isfinite(volume)) {
        if (lane == 0u) {
            atomicOr(error, ErrorInvalidVolume);
            residual[cell] = glm::vec4(0.0f);
        }
        return;
    }
    double3 sum = cudaMath::zero3();
    const uint32_t begin = incidenceOffsets[cell];
    const uint32_t end = incidenceOffsets[cell + 1u];
#pragma unroll 1
    for (uint32_t incidence = begin + lane; incidence < end;
         incidence += ResidualLanes) {
        const uint32_t entry = incidenceFaces[incidence];
        const float4 flux = __ldg(
            faceMomentumFlux + incidenceFaceIndex(entry));
        const uint32_t sign = entry & 0x80000000u;
        sum.x += double(__uint_as_float(__float_as_uint(flux.x) ^ sign));
        sum.y += double(__uint_as_float(__float_as_uint(flux.y) ^ sign));
        sum.z += double(__uint_as_float(__float_as_uint(flux.z) ^ sign));
    }
    const uint32_t mask =
        ((1u << ResidualLanes) - 1u)
        << ((threadIdx.x & 31u) - lane);
#pragma unroll
    for (uint32_t offset = ResidualLanes / 2u; offset > 0u;
         offset >>= 1u) {
        const double x = __shfl_down_sync(
            mask, sum.x, offset, ResidualLanes);
        const double y = __shfl_down_sync(
            mask, sum.y, offset, ResidualLanes);
        const double z = __shfl_down_sync(
            mask, sum.z, offset, ResidualLanes);
        if (lane < offset) {
            sum.x += x;
            sum.y += y;
            sum.z += z;
        }
    }
    if (lane == 0u) {
        sum = cudaMath::mul3(sum, -1.0 / volume);
        residual[cell] = glm::vec4(
            float(sum.x), float(sum.y), float(sum.z), 0.0f);
    }
}

bool CFDSolver::evaluateMomentum(
    const glm::vec4* velocity,
    const float* faceFlux,
    glm::vec4* residual,
    float viscosity,
    cudaStream_t stream) {
    if (runtime == nullptr || !reconstruction.ready() ||
        velocity == nullptr || faceFlux == nullptr || residual == nullptr ||
        momentum.coefficients.get() == nullptr ||
        momentum.faceMomentumFlux.get() == nullptr ||
        momentum.error.get() == nullptr ||
        viscous.cellGradients.get() == nullptr ||
        runtime->viscousFaceGeometryCuda() == nullptr ||
        boundaryConditionGpu.size() < boundaryConditionCount()) {
        return false;
    }
    if (!std::isfinite(viscosity) || viscosity < 0.0f) {
        return false;
    }
    if (!reconstruction.reconstruct(
            velocity, momentum.coefficients.get(), momentum.error.get(),
            stream)) {
        return false;
    }

    if (viscosity > 0.0f && runtime->getFluidNodeCount() > 0u) {
        fluidkernels::publishVelocityGradients(
            runtime->getFluidNodeCount(),
            reconstruction.cellGeometry().get(),
            momentum.coefficients.get(),
            viscous.cellGradients.get(),
            stream);
    }

    momentumKernels::launchMomentumFluxes(
        momentumFluxMode,
        runtime->flowFaceCount(),
        runtime->flowBoundaryFaceCount(),
        runtime->faceCellsCuda(),
        runtime->faceAreaVectorsCuda(),
        runtime->viscousFaceGeometryCuda(),
        runtime->boundaryFacesCuda(),
        boundaryConditionGpu.get(),
        boundaryConditionCount(),
        viscous.cellGradients.get(),
        momentum.coefficients.get(),
        velocity,
        reconstruction.faceConvectiveMoments().get(),
        viscosity,
        faceFlux,
        momentum.faceMomentumFlux.get(),
        momentum.error.get(),
        stream);
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "launch momentum face fluxes")) {
        return false;
    }

    if (runtime->getFluidNodeCount() > 0u) {
        constexpr uint32_t CellsPerBlock = BlockSize / ResidualLanes;
        const uint32_t blocks =
            (runtime->getFluidNodeCount() + CellsPerBlock - 1u) /
            CellsPerBlock;
        accumulateMomentumResidualKernel<<<blocks, BlockSize, 0, stream>>>(
            runtime->getFluidNodeCount(),
            runtime->incidenceOffsetsCuda(),
            runtime->incidenceFacesCuda(),
            momentum.faceMomentumFlux.get(),
            runtime->cellVolumesCuda(),
            residual,
            momentum.error.get());
    }
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch momentum residual");
}

} // namespace cfd
